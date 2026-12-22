"""Low-rank ACG tail probabilities (GPU): two independent integrators and the equal-coefficient P48 route.

Model (src/sl02/acg.py): Sigma = I + V diag(exp(h) - 1) V'.  For a unit key k with c = V'k and
b = sqrt(1 - |c|^2),  P(|k'X| > tau |X|), X ~ N(0, Sigma), is P(Q > 0) for the Gaussian quadratic form

    Q = X'(k k' - tau^2 I) X.

In the 9-dimensional span of the axes and k_perp the form has one positive eigenvalue a and eight negative
eigenvalues -b_i (the eigenvalues of  s s' - tau^2 D, D = diag(e^h, 1), s = D^{1/2}(c, b)); the remaining
d - 9 directions contribute the (d-r-1)-fold eigenvalue -tau^2.

(a) Craig:        P = (2/pi) int_0^{pi/2} prod_i (1 + b_i/(a sin^2 phi))^{-m_i/2} dphi
(b) Gil-Pelaez:   P = 1/2 + (1/pi) int_0^inf Im phi(u)/u du,  phi(u) = (1 - 2iu a)^{-1/2} prod_i (1 + 2iu b_i)^{-m_i/2}
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from . import gpu
from . import gpu_special as S
from .contracts import ContractError

F64, C128 = torch.float64, torch.complex128


@dataclass(frozen=True)
class AcgResolution:
    name: str
    craig_order: int
    craig_panels: int
    gp_order: int
    gp_width: float      # panel width of the Gil-Pelaez integral (in units of 1/(d tau^2) scaled u)
    decay: float


ARES1 = AcgResolution("R1", craig_order=24, craig_panels=8, gp_order=16, gp_width=0.5, decay=44.0)
ARES2 = AcgResolution("R2", craig_order=32, craig_panels=14, gp_order=24, gp_width=0.25, decay=54.0)


def eigen_block(h, c, tau: float):
    """Eigenvalues of  s s' - tau^2 D  (batched): returns (a [B,K], negatives b [B,K,8]) for h [B,r], c [B,K,r]."""
    B, K, r = c.shape
    c2 = (c * c).sum(-1)
    b = torch.sqrt(torch.clamp(1.0 - c2, min=0.0))
    kappa = torch.cat([c, b[..., None]], dim=-1)                       # [B,K,r+1]
    scale = torch.cat([torch.exp(h), torch.ones(B, 1, dtype=F64, device=h.device)], dim=-1)   # [B,r+1]
    s = torch.sqrt(scale)[:, None, :] * kappa
    m = s[..., :, None] * s[..., None, :] - (tau * tau) * torch.diag_embed(scale)[:, None, :, :]
    vals = torch.linalg.eigvalsh(m)                                    # ascending
    pos = vals[..., -1]
    neg = -vals[..., :-1]                                              # [B,K,r] positive numbers
    if bool((pos <= 0).any()) or bool((neg <= 0).any()):
        raise ContractError("ACG quadratic form has unexpected inertia")
    return pos, neg


def tail_craig(h, c, taus, d: int, res: AcgResolution = ARES1):
    """Method (a): Craig-type 1-D integral with Gauss-Legendre panels on [0, pi/2]."""
    h, c = h.to(F64), c.to(F64)
    B, K, r = c.shape
    out = torch.empty(B, K, len(taus), dtype=F64, device=h.device)
    # panels split at geometric points near 0 where the integrand switches on
    edges = [0.0] + [math.pi / 2 * (0.5 ** k) for k in range(res.craig_panels - 1, 0, -1)] + [math.pi / 2]
    nodes, weights = [], []
    z, w = S.gauss_legendre(res.craig_order)
    for lo, hi in zip(edges[:-1], edges[1:]):
        half = (hi - lo) / 2
        nodes.append(lo + half + half * z)
        weights.append(half * w)
    phi = torch.cat(nodes)
    wphi = torch.cat(weights)
    inv_sin2 = 1.0 / torch.sin(phi) ** 2
    per_item = len(phi) * 8 * (r + 4)
    tile = max(1, min(K, gpu.plan_tile(per_item * B, fraction=0.45)))
    guard = gpu.OomGuard("acg-craig", tile)
    for ti, tau in enumerate(taus):
        start = 0
        while start < K:
            def run(size, start=start, tau=tau, ti=ti):
                stop = min(K, start + size)
                a, neg = eigen_block(h, c[:, start:stop], float(tau))
                x = inv_sin2[None, None, :] / a[..., None]               # [B,k,P]
                expo = torch.zeros_like(x)
                for i in range(neg.shape[-1]):
                    expo = expo + torch.log1p(neg[..., i, None] * x)
                expo = expo + (d - r - 1) * torch.log1p((tau * tau) * x)
                out[:, start:stop, ti] = (2.0 / math.pi) * (wphi * torch.exp(-0.5 * expo)).sum(-1)
                return stop
            start = guard.run(run)
    return out


def tail_gil_pelaez(h, c, taus, d: int, res: AcgResolution = ARES1):
    """Method (b): characteristic-function inversion of P(Q > 0) (Gil-Pelaez), composite Gauss-Legendre in u."""
    h, c = h.to(F64), c.to(F64)
    B, K, r = c.shape
    out = torch.empty(B, K, len(taus), dtype=F64, device=h.device)
    z, w = S.gauss_legendre(res.gp_order)
    for ti, tau in enumerate(taus):
        t2 = float(tau) ** 2
        # |phi(u)| <= (1 + 4 u^2 tau^4)^{-(d-9)/4}: truncate where this is below exp(-decay)
        u_max = (1.0 / (2.0 * t2)) * math.sqrt(math.expm1(4.0 * res.decay / (d - r - 1)))
        n_panels = max(2, int(math.ceil(u_max / (res.gp_width / max(1.0, (d - r - 1) * t2 / 10.0)))))
        edges = torch.linspace(0.0, u_max, n_panels + 1, dtype=F64, device=h.device)
        half = (edges[1:] - edges[:-1]) / 2
        mid = edges[:-1] + half
        u = (mid[:, None] + half[:, None] * z[None, :]).reshape(-1)
        wu = (half[:, None] * w[None, :]).reshape(-1)
        per_item = len(u) * 16 * (r + 6)
        tile = max(1, min(K, gpu.plan_tile(per_item * B, fraction=0.45)))
        guard = gpu.OomGuard("acg-gilpelaez", tile)
        start = 0
        while start < K:
            def run(size, start=start, ti=ti, t2=t2):
                stop = min(K, start + size)
                a, neg = eigen_block(h, c[:, start:stop], float(tau))
                uu = u[None, None, :]
                # log phi(u) = -1/2 log(1 - 2iu a) - 1/2 sum_i log(1 + 2iu b_i) - (d-9)/2 log(1 + 2iu tau^2)
                log_phi = -0.5 * torch.log(torch.complex(torch.ones_like(uu * a[..., None]), -2.0 * uu * a[..., None]))
                for i in range(neg.shape[-1]):
                    log_phi = log_phi - 0.5 * torch.log(torch.complex(torch.ones_like(uu * a[..., None]), 2.0 * uu * neg[..., i, None]))
                log_phi = log_phi - 0.5 * (d - r - 1) * torch.log(torch.complex(torch.ones_like(uu * a[..., None]),
                                                                        2.0 * uu * t2 * torch.ones_like(a[..., None])))
                integrand = torch.exp(log_phi).imag / uu
                out[:, start:stop, ti] = 0.5 + (wu * integrand).sum(-1) / math.pi
                return stop
            start = guard.run(run)
    return out


# ------------------------------------------------------------- equal-coefficient fast paths (P48 on GPU)
def acg_gaussian_form_equal(d: int, r: int, h: float, a, b, taus, order: int):
    """P48 ``acg_gaussian_form`` (signed-spectrum Craig integral on 2x2 blocks) for equal log-shapes."""
    spread = math.exp(h)
    root = math.sqrt(spread)
    ang, wts = S.gauss_legendre(order)
    half = math.pi / 4
    angle = half + half * ang
    wts = half * wts
    inv_sine = 1.0 / torch.sin(angle) ** 2
    answers = torch.empty(len(a), len(taus), dtype=F64, device=a.device)
    for j, tau in enumerate(taus):
        sq = float(tau) ** 2
        # eigenvalues of outer(direction,direction) - sq*diag([spread,1]) for direction=[root*pa, pb]
        d0 = root * a
        d1 = b
        m00 = d0 * d0 - sq * spread
        m01 = d0 * d1
        m11 = d1 * d1 - sq
        tr = m00 + m11
        det = m00 * m11 - m01 * m01
        disc = torch.sqrt(torch.clamp(tr * tr / 4 - det, min=0.0))
        negative = tr / 2 - disc
        positive = tr / 2 + disc
        if bool(((negative >= 0) | (positive <= 0)).any()):
            raise ContractError("Unexpected ACG quadratic-form inertia")
        x = inv_sine[None, :] / positive[:, None]
        log_density = ((r - 1) * torch.log1p(spread * sq * x) + (d - r - 1) * torch.log1p(sq * x)
                       + torch.log1p(-negative[:, None] * x))
        answers[:, j] = 2.0 / math.pi * (wts[None, :] * torch.exp(-0.5 * log_density)).sum(-1)
    return answers


def radial_equal_acg(d: int, r: int, h: float, a, b, taus, order: int):
    """Equal-coefficient ACG by conditioning on the subspace energy (P48 ``radial``, spread = e^h)."""
    from .gpu_bingham import _density_scaled_radius, _sphere_upper
    spread = math.exp(h)
    cuts = (4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0, 512.0, 1024.0)
    x, wx = S.composite_legendre(order, 0.0, float(d), cuts)
    mass = wx * _density_scaled_radius(x, d, r, 0.0)
    norm = mass.sum()
    t0 = x / d
    t = spread * t0 / (1 + (spread - 1) * t0)
    ang, aw = S.gauss_jacobi(order, (r - 3) / 2.0, (r - 3) / 2.0)
    aw = aw / aw.sum()
    if bool((b < 2e-13).any()):
        raise ContractError("aligned key: the radial equal-coefficient path does not support |k_perp| ~ 0")
    answers = torch.empty(len(a), len(taus), dtype=F64, device=a.device)
    mean = torch.sqrt(t)[None, :, None] * ang[None, None, :] * a[:, None, None]
    denom = b[:, None, None] * torch.sqrt(1.0 - t)[None, :, None]
    weight = mass[:, None] * aw[None, :]
    for j, tau in enumerate(taus):
        tail = _sphere_upper((float(tau) - mean) / denom, d - r) + _sphere_upper((float(tau) + mean) / denom, d - r)
        answers[:, j] = (weight[None] * tail).sum((1, 2)) / norm
    return answers
