"""CUDA float64 special functions and quadrature rules for the H4 numerics.

Everything here runs on the GPU (torch, float64/complex128); scipy is *not* used at run time.

* Gauss-Legendre / Gauss-Jacobi rules by Golub-Welsch with Newton polishing,
* regularised incomplete beta (modified Lentz continued fraction) and the uniform-sphere tail,
* log of Kummer's 1F1 for positive arguments (log-sum of a positive series),
* the Faddeeva function / complex erfc (Weideman rational approximation, coefficients built with an FFT).
"""
from __future__ import annotations

import math
from functools import lru_cache

import torch

from . import gpu

F64 = torch.float64
C128 = torch.complex128


def dev():
    return gpu.device()


def tensor(value, dtype=F64):
    return torch.as_tensor(value, dtype=dtype, device=dev())


# --------------------------------------------------------------------------- quadrature
def _jacobi_coefficients(n: int, alpha: float, beta: float):
    """Orthonormal three-term recurrence of the Jacobi weight (1-x)^alpha (1+x)^beta on [-1,1].

    Returns (a[0..n], b[0..n], mu0) with  x p_k = b_{k+1} p_{k+1} + a_k p_k + b_k p_{k-1}  (b_0 unused).
    """
    k = torch.arange(0, n + 1, dtype=F64, device=dev())
    s = alpha + beta
    a = (beta * beta - alpha * alpha) / ((2 * k + s) * (2 * k + s + 2))
    a[0] = (beta - alpha) / (s + 2)  # k = 0 would be 0/0 when alpha + beta = 0
    b = torch.zeros(n + 1, dtype=F64, device=dev())
    kk = k[1:]
    num = 4 * kk * (kk + alpha) * (kk + beta) * (kk + s)
    den = (2 * kk + s) ** 2 * (2 * kk + s + 1) * (2 * kk + s - 1)
    b[1:] = torch.sqrt(num / den)
    mu0 = 2.0 ** (alpha + beta + 1) * math.exp(math.lgamma(alpha + 1) + math.lgamma(beta + 1) - math.lgamma(alpha + beta + 2))
    return a, b, mu0


def _orthonormal_eval(x, a, b, mu0, n):
    """p_0..p_{n-1}(x) squared sum, p_n(x) and p_n'(x) for orthonormal polynomials (vectorised in x)."""
    p_prev = torch.zeros_like(x)
    p = torch.full_like(x, 1.0 / math.sqrt(mu0))
    dp_prev = torch.zeros_like(x)
    dp = torch.zeros_like(x)
    sumsq = torch.zeros_like(x)
    for k in range(n):
        sumsq = sumsq + p * p
        nxt = ((x - a[k]) * p - b[k] * p_prev) / b[k + 1]
        dnxt = (p + (x - a[k]) * dp - b[k] * dp_prev) / b[k + 1]
        p_prev, p = p, nxt
        dp_prev, dp = dp, dnxt
    return sumsq, p, dp


@lru_cache(maxsize=64)
def _rule_cached(n: int, alpha: float, beta: float):
    a, b, mu0 = _jacobi_coefficients(n, alpha, beta)
    jac = torch.diag(a[:n]) + torch.diag(b[1:n], 1) + torch.diag(b[1:n], -1)
    values, vectors = torch.linalg.eigh(jac)
    x = values.clone()
    for _ in range(4):  # Newton polishing of the roots of p_n
        _, p, dp = _orthonormal_eval(x, a, b, mu0, n)
        x = x - p / dp
    sumsq, _, _ = _orthonormal_eval(x, a, b, mu0, n)
    w = 1.0 / sumsq
    return x, w


def gauss_jacobi(n: int, alpha: float = 0.0, beta: float = 0.0):
    """Nodes/weights of the n-point Gauss-Jacobi rule on [-1,1] for (1-x)^alpha (1+x)^beta (CUDA float64)."""
    x, w = _rule_cached(int(n), float(alpha), float(beta))
    return x, w


def gauss_legendre(n: int):
    return gauss_jacobi(n, 0.0, 0.0)


def composite_legendre(order: int, start: float, stop: float, cuts=()):
    """Gauss-Legendre of ``order`` points on every panel of [start, stop] split at ``cuts``."""
    z, w = gauss_legendre(order)
    points = [float(start)] + [float(c) for c in cuts if start < c < stop] + [float(stop)]
    edges = tensor(points)
    half = (edges[1:] - edges[:-1]) / 2
    mid = edges[:-1] + half
    nodes = (mid[:, None] + half[:, None] * z[None, :]).reshape(-1)
    weights = (half[:, None] * w[None, :]).reshape(-1)
    return nodes, weights


# ------------------------------------------------------------------ incomplete beta, spheres
def lgamma_diff(a, b):
    """lgamma(a + b) - lgamma(a) without the catastrophic cancellation for large ``a`` (Stirling difference)."""
    a, b = torch.broadcast_tensors(a, b)
    z2 = a + b
    direct = torch.lgamma(z2) - torch.lgamma(a)
    big = (a >= 40.0) & (z2 >= 40.0)
    z1 = torch.where(big, a, torch.full_like(a, 40.0))
    z2s = torch.where(big, z2, torch.full_like(a, 40.0))
    bs = torch.where(big, b, torch.zeros_like(b))
    stirling = ((z1 - 0.5) * torch.log1p(bs / z1) + bs * torch.log(z2s) - bs
                + (1.0 / 12.0) * (1.0 / z2s - 1.0 / z1)
                - (1.0 / 360.0) * (z2s ** -3 - z1 ** -3)
                + (1.0 / 1260.0) * (z2s ** -5 - z1 ** -5)
                - (1.0 / 1680.0) * (z2s ** -7 - z1 ** -7))
    return torch.where(big, stirling, direct)


def log_beta(a, b):
    """log B(a, b) (cancellation-free when one argument is large and the other moderate)."""
    a, b = torch.broadcast_tensors(a, b)
    small = torch.minimum(a, b)
    large = torch.maximum(a, b)
    return torch.lgamma(small) - lgamma_diff(large, small)


def _beta_cf(a, b, x, max_iter: int = 3000):
    """Modified Lentz evaluation of the incomplete-beta continued fraction (valid for x < (a+1)/(a+b+2))."""
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = torch.ones_like(x)
    d = 1.0 - qab * x / qap
    d = torch.where(d.abs() < tiny, torch.full_like(d, tiny), d)
    d = 1.0 / d
    h = d.clone()
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = torch.where(d.abs() < tiny, torch.full_like(d, tiny), d)
        c = 1.0 + aa / c
        c = torch.where(c.abs() < tiny, torch.full_like(c, tiny), c)
        d = 1.0 / d
        h = h * d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = torch.where(d.abs() < tiny, torch.full_like(d, tiny), d)
        c = 1.0 + aa / c
        c = torch.where(c.abs() < tiny, torch.full_like(c, tiny), c)
        d = 1.0 / d
        delta = d * c
        h = h * delta
        if m % 4 == 0 and bool(((delta - 1.0).abs() < 2e-15).all()):
            break
    return h


def betainc_pair(a, b, x):
    """(I_x(a,b), 1 - I_x(a,b)) with the smaller of the two computed directly (no cancellation).

    ``a``, ``b`` and ``x`` broadcast; x in [0,1].
    """
    a, b, x = torch.broadcast_tensors(tensor(a), tensor(b), tensor(x))
    flag = x < (a + 1.0) / (a + b + 2.0)
    aa = torch.where(flag, a, b)
    bb = torch.where(flag, b, a)
    xx = torch.where(flag, x, 1.0 - x)
    interior = (xx > 0) & (xx < 1)
    xs = torch.where(interior, xx, torch.full_like(xx, 0.5))
    log_front = aa * torch.log(xs) + bb * torch.log1p(-xs) - log_beta(aa, bb)
    value = torch.exp(log_front) * _beta_cf(aa, bb, xs) / aa
    value = torch.where(interior, value, torch.where(xx <= 0, torch.zeros_like(value), torch.ones_like(value)))
    value = torch.where(torch.isnan(x), torch.full_like(value, float("nan")), value)
    lower = torch.where(flag, value, 1.0 - value)
    upper = torch.where(flag, 1.0 - value, value)
    return lower, upper


def betaincc(a, b, x):
    """Regularised upper incomplete beta function 1 - I_x(a, b)."""
    return betainc_pair(a, b, x)[1]


def sphere_tail(tau, dimension: int):
    """P(|u_1| > tau) for u uniform on the unit sphere of R^dimension."""
    tau = tensor(tau)
    return betaincc(0.5, (dimension - 1) / 2.0, torch.clamp(tau, 0.0, 1.0) ** 2)


# -------------------------------------------------------------------------------- 1F1
def log_hyp1f1(a: float, b: float, x):
    """log 1F1(a; b; x) for a, b > 0 and x >= 0 by a positive series (accurate to ~1e-13 relative)."""
    x = tensor(x)
    xmax = float(x.max().item()) if x.numel() else 0.0
    n_terms = int(xmax + 200 + 30 * math.sqrt(xmax + 1.0))
    while True:
        k = torch.arange(0, n_terms, dtype=F64, device=dev())
        increments = torch.log(a + k) - torch.log(b + k) - torch.log(k + 1.0)  # log of (a)_k+1/(b)_k+1 /(k+1)
        flat = x.reshape(-1)
        safe = torch.where(flat > 0, flat, torch.ones_like(flat))
        log_terms = torch.cumsum(increments[None, :] + torch.log(safe)[:, None], dim=1)
        log_terms = torch.cat([torch.zeros(flat.shape[0], 1, dtype=F64, device=dev()), log_terms], dim=1)
        total = torch.logsumexp(log_terms, dim=1)
        tail_ok = bool((log_terms[:, -1] < total - 40.0).all())
        if tail_ok or n_terms > 400_000:
            if not tail_ok:
                raise FloatingPointError("1F1 series did not converge")
            break
        n_terms *= 2
    result = torch.where(flat > 0, total, torch.zeros_like(total))
    return result.reshape(x.shape)


# ---------------------------------------------------------- Faddeeva function / complex erfc
@lru_cache(maxsize=4)
def _weideman(n_terms: int):
    big_m = 2 * n_terms
    big_m2 = 2 * big_m
    length = math.sqrt(n_terms / math.sqrt(2.0))
    k = torch.arange(-big_m + 1, big_m, dtype=F64, device=dev())
    theta = k * math.pi / big_m
    t = length * torch.tan(theta / 2)
    f = torch.exp(-t * t) * (length * length + t * t)
    f = torch.cat([torch.zeros(1, dtype=F64, device=dev()), f])
    shifted = torch.fft.fftshift(f)
    a = torch.fft.fft(shifted).real / big_m2
    a = torch.flip(a[1:n_terms + 1], dims=(0,))
    return a, length


def faddeeva(z, n_terms: int = 64):
    """Faddeeva function w(z) = exp(-z^2) erfc(-iz) for Im z >= 0 (Weideman 1994, ~1e-15 for N = 64)."""
    a, length = _weideman(n_terms)
    z = z.to(C128)
    denom = length - 1j * z
    big_z = (length + 1j * z) / denom
    p = torch.zeros_like(z) + a[0]
    for coefficient in a[1:]:
        p = p * big_z + coefficient
    return 2.0 * p / (denom * denom) + (1.0 / math.sqrt(math.pi)) / denom


def erfc_complex(zeta, n_terms: int = 64):
    """erfc(zeta) for Re zeta >= 0, complex128 (exp(-zeta^2) w(i zeta))."""
    zeta = zeta.to(C128)
    return torch.exp(-zeta * zeta) * faddeeva(1j * zeta, n_terms)
