"""Rank-r Bingham on the unit sphere of R^d: exact normaliser and two independent tail integrators (GPU).

Model (see src/sl02/directional.py): density w.r.t. the uniform sphere measure
    f(u) = exp(sum_j theta_j (d (v_j.u)^2 - 1)) / Z(theta),     lam_j = d theta_j,  A = V diag(lam) V'.

With W(t) = int_{R^d} h(x) exp(x'Ax) delta(|x|^2 - t) dx the Laplace transform is a Gaussian integral:

    h = 1                         :  pi^{d/2} det(zI - A)^{-1/2},      det = z^{d-r} prod_j (z - lam_j)
    h = 1[|k'x| > tau]            :  the same times erfc(tau / sqrt(Q(z))),   Q(z) = k'(zI-A)^{-1}k
                                      = (1 - |c|^2)/z + sum_j c_j^2/(z - lam_j),   c = V'k.

W(1) is (surface area / 2) times the sphere expectation, so

    E_unif[exp(u'Au)]                = Gamma(d/2) * (1/2 pi i) int e^z z^{-(d-r)/2} prod_j (z-lam_j)^{-1/2} dz
    P_model(|k'u| > tau)             = [ (1/2 pi i) int e^z det^{-1/2} erfc(tau/sqrt(Q)) dz ]
                                       / [ (1/2 pi i) int e^z det^{-1/2} dz ].

Method A ("slab")        evaluates the erfc inside the Bromwich integral (Faddeeva function).
Method B ("conditional") conditions on x = k'u: the marginal Gaussian density (pi Q)^{-1/2} exp(-x^2/Q) is
                         integrated over x numerically (Gauss-Legendre) instead of in closed form, and the
                         normalisation is obtained from the same x-quadrature over the whole support.  No erfc.

The vertical contour passes through the saddle z* of g(z) = z - (d-r)/2 log z - 1/2 sum log(z-lam_j); the
trapezoid rule on it has (i) a truncation range fixed by the decay of |e^g| and (ii) an aliasing error
sum_{m>=1} W(1+mT) e^{-z* m T} (T = 2 pi / h) that is bounded and driven below e^{-alias}.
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
class Resolution:
    """Controls of one contour/quadrature resolution."""
    name: str
    decay: float        # truncate where |e^{g - g*}| < e^{-decay}
    alias: float        # trapezoid aliasing bound e^{-alias}
    step_scale: float   # multiplies the contour step h
    xi_panels: int      # method B: panels in x above tau
    xi_order: int       # method B: Gauss-Legendre points per panel
    xi_inner_order: int


RES1 = Resolution("R1", decay=36.0, alias=36.0, step_scale=1.0, xi_panels=5, xi_order=10, xi_inner_order=12)
RES2 = Resolution("R2", decay=48.0, alias=48.0, step_scale=0.75, xi_panels=7, xi_order=14, xi_inner_order=18)
MAX_NODES = 120_000


def _g_prime(z, lam, d, r):
    return 1.0 - (d - r) / (2.0 * z) - 0.5 * (1.0 / (z[..., None] - lam)).sum(-1)


def saddle(lam, d: int, r: int):
    """Unique root z* > max(lam, 0) of g'(z) = 0 (g' is strictly increasing from -inf to 1)."""
    lo0 = torch.clamp(lam.max(dim=-1).values, min=0.0)
    lo = lo0.clone()
    hi = lo0 + float(d + r)
    for _ in range(110):
        mid = 0.5 * (lo + hi)
        positive = _g_prime(mid, lam, d, r) > 0
        hi = torch.where(positive, mid, hi)
        lo = torch.where(positive, lo, mid)
    z = 0.5 * (lo + hi)
    for _ in range(3):  # Newton polish
        g1 = _g_prime(z, lam, d, r)
        g2 = (d - r) / (2.0 * z * z) + 0.5 * (1.0 / (z[..., None] - lam) ** 2).sum(-1)
        z_new = z - g1 / g2
        z = torch.where(z_new > lo0, z_new, z)
    return z


@dataclass
class Plan:
    z_star: torch.Tensor      # [B]
    h: torch.Tensor           # [B] contour step
    n_nodes: int
    y: torch.Tensor           # [B, N]  nodes n*h (n = 0..N-1)
    coef: torch.Tensor        # [B, N]  (h / 2 pi) * c_n,   c_0 = 1, c_n = 2
    g_star: torch.Tensor      # [B]     g(z*)
    omega: torch.Tensor       # [B, N]  complex  exp(g(z*+iy) - g(z*))
    zm: torch.Tensor | None   # [B, N, r] complex  z_n - lam_j
    z: torch.Tensor | None    # [B, N] complex z_n
    t_alias: torch.Tensor     # [B] 2 pi / h
    lam_plus: torch.Tensor    # [B] max(lam, 0)


def _plan(lam, d: int, res: Resolution, *, resolvent: bool = True) -> Plan:
    B, r = lam.shape
    zs = saddle(lam, d, r)
    s = zs[:, None] - lam                               # [B, r] > 0
    lam_plus = torch.clamp(lam.max(dim=-1).values, min=0.0)
    delta = zs - lam_plus
    # ---- truncation half range Y: Re(g(z*) - g(z*+iy)) = decay (monotone in y)
    def drop(y):
        return ((d - r) / 4.0) * torch.log1p((y / zs) ** 2) + 0.25 * torch.log1p((y[:, None] / s) ** 2).sum(-1)
    y_hi = zs * torch.sqrt(torch.expm1(torch.full_like(zs, 4.0 * res.decay / max(d - r, 1.0)))) * 1.5 + 1.0
    y_hi = torch.maximum(y_hi, 8.0 / torch.sqrt((d - r) / (2.0 * zs ** 2) + 1e-30))
    y_lo = torch.zeros_like(zs)
    for _ in range(100):
        mid = 0.5 * (y_lo + y_hi)
        small = drop(mid) < res.decay
        y_lo = torch.where(small, mid, y_lo)
        y_hi = torch.where(small, y_hi, mid)
    y_max = y_hi
    # ---- aliasing: smallest T with (d/2-1) ln(1+T) + lam+ - sum(lam)/d - delta T + alias <= 0 on the decreasing branch
    const = lam_plus - lam.sum(-1) / d + res.alias
    def f(T):
        return (d / 2.0 - 1.0) * torch.log1p(T) + const - delta * T
    t_peak = torch.clamp((d / 2.0 - 1.0) / delta - 1.0, min=0.0)
    t_hi = t_peak + 1.0
    for _ in range(80):
        t_hi = torch.where(f(t_hi) > 0, 2.0 * t_hi + 1.0, t_hi)
    t_lo = t_peak
    for _ in range(100):
        mid = 0.5 * (t_lo + t_hi)
        up = f(mid) > 0
        t_lo = torch.where(up, mid, t_lo)
        t_hi = torch.where(up, t_hi, mid)
    T = torch.clamp(t_hi, min=2.0)
    h = (2.0 * math.pi / T) * res.step_scale
    n_block = torch.ceil(y_max / h) + 2                  # nodes needed by every block
    n_nodes = int(n_block.max().item())
    if n_nodes > MAX_NODES:
        raise ContractError(f"Bromwich contour needs {n_nodes} nodes; the dimension is too small for a vertical contour")
    n = torch.arange(n_nodes, dtype=F64, device=h.device)
    y = h[:, None] * n[None, :]
    c = torch.full((n_nodes,), 2.0, dtype=F64, device=h.device)
    c[0] = 1.0
    # nodes beyond a block's own range are masked so that a block's result does not depend on its batch mates
    coef = (h / (2.0 * math.pi))[:, None] * c[None, :] * (n[None, :] < n_block[:, None]).to(F64)
    log_mag = (-((d - r) / 4.0) * torch.log1p((y / zs[:, None]) ** 2)
               - 0.25 * torch.log1p((y[:, :, None] / s[:, None, :]) ** 2).sum(-1))
    phase = (y - ((d - r) / 2.0) * torch.atan(y / zs[:, None])
             - 0.5 * torch.atan(y[:, :, None] / s[:, None, :]).sum(-1))
    omega = torch.exp(log_mag) * torch.complex(torch.cos(phase), torch.sin(phase))
    g_star = zs - ((d - r) / 2.0) * torch.log(zs) - 0.5 * torch.log(s).sum(-1)
    if resolvent:
        z = torch.complex(zs[:, None].expand(B, n_nodes).contiguous(), y)
        zm = torch.complex((zs[:, None] - lam)[:, None, :].expand(B, n_nodes, r).contiguous(),
                           y[:, :, None].expand(B, n_nodes, r).contiguous())
    else:
        z = zm = None
    return Plan(zs, h, n_nodes, y, coef, g_star, omega, zm, z, 2.0 * math.pi / h, lam_plus)


def log_partition(theta, d: int, res: Resolution = RES2, *, derivatives: bool = True):
    """log Z(theta), grad (B,r) and Hessian (B,r,r) with respect to theta (exact normaliser).

    Z(theta) = E_unif[exp(sum_j theta_j (d w_j^2 - 1))],  w_j = v_j.u.
    """
    theta = theta.to(F64)
    bad = ~torch.isfinite(theta).all(dim=-1)                 # non-finite parameters: NaN result, never a default
    theta = torch.where(bad[:, None], torch.zeros_like(theta), theta)
    lam = d * theta
    B, r = lam.shape
    plan = _plan(lam, d, res, resolvent=derivatives)
    wr = plan.coef * plan.omega.real
    j_norm = wr.sum(-1)
    if bool((j_norm <= 0).any()):
        raise ContractError("Bromwich normaliser is not positive")
    logz = (-theta.sum(-1) + math.lgamma(d / 2.0) + plan.g_star + torch.log(j_norm))
    logz = torch.where(bad, torch.full_like(logz, float("nan")), logz)
    if not derivatives:
        return logz, None, None
    inv = 1.0 / plan.zm                                  # [B,N,r] complex
    weight = (plan.coef.to(C128) * plan.omega)           # [B,N]
    first = 0.5 * inv                                    # d/d lam_j  of log integrand
    mean_first = (weight[:, :, None] * first).real.sum(1) / j_norm[:, None]          # [B,r]
    second = 0.25 * inv[:, :, :, None] * inv[:, :, None, :]
    eye = torch.eye(r, dtype=F64, device=lam.device)
    second = second + 0.5 * (inv * inv)[:, :, :, None] * eye
    mean_second = (weight[:, :, None, None] * second).real.sum(1) / j_norm[:, None, None]
    grad_lam = mean_first
    hess_lam = mean_second - grad_lam[:, :, None] * grad_lam[:, None, :]
    grad = -1.0 + d * grad_lam
    hess = (d * d) * hess_lam
    nan = float("nan")
    grad = torch.where(bad[:, None], torch.full_like(grad, nan), grad)
    hess = torch.where(bad[:, None, None], torch.full_like(hess, nan), hess)
    return logz, grad, hess


def _key_terms(c, r):
    c2 = c * c
    b2 = torch.clamp(1.0 - c2.sum(-1), min=0.0)
    return c2, b2


def _resolvent_q(plan: Plan, c2, b2):
    """Q(z_n) = b2/z_n + sum_j c2_j/(z_n - lam_j) for every key: [B,K,N] complex."""
    inv_z = 1.0 / plan.z                                   # [B,N]
    inv_zm = (1.0 / plan.zm)                               # [B,N,r]
    q = torch.einsum("bkj,bnj->bkn", c2.to(C128), inv_zm)
    return q + b2.to(C128)[:, :, None] * inv_z[:, None, :]


def tail_slab(lam, c, taus, d: int, res: Resolution = RES1, plan: Plan | None = None):
    """Method A: P(|k'u| > tau) for all blocks/keys/taus with erfc inside the Bromwich integral.

    lam [B,r] (= d*theta), c [B,K,r] (= V'k per block), taus [T]  ->  [B,K,T] float64.
    """
    lam, c = lam.to(F64), c.to(F64)
    B, K, r = c.shape
    plan = plan or _plan(lam, d, res)
    c2, b2 = _key_terms(c, r)
    j_norm = (plan.coef * plan.omega.real).sum(-1)       # [B]
    out = torch.empty(B, K, len(taus), dtype=F64, device=lam.device)
    w = (plan.coef.to(C128) * plan.omega)                # [B,N]
    per_item = plan.n_nodes * 16 * 14 * max(len(taus), 1)
    tile = max(1, min(K, gpu.plan_tile(per_item * B, fraction=0.45)))
    guard = gpu.OomGuard("bingham-slab", tile)
    start = 0
    while start < K:
        def run(size, start=start):
            stop = min(K, start + size)
            q = _resolvent_q(plan, c2[:, start:stop], b2[:, start:stop])      # [b,k,N]
            sq = torch.sqrt(q)
            for ti, tau in enumerate(taus):
                zeta = float(tau) / sq
                erf = S.erfc_complex(zeta, 48)
                num = (w[:, None, :] * erf).real.sum(-1)
                out[:, start:stop, ti] = num / j_norm[:, None]
            return stop
        start = guard.run(run)
    return out


def _xi_rule(tau: float, xi_max, res: Resolution):
    """Per-block nodes/weights of the x-quadrature: [0, tau] and [tau, xi_max] (quadratically clustered at tau).

    xi_max [B] -> (inner_x [m1], inner_w [m1], outer_x [B,m2], outer_w [B,m2]).
    """
    z, w = S.gauss_legendre(res.xi_order)
    zi, wi = S.gauss_legendre(res.xi_inner_order)
    half = tau / 2.0
    inner_x = half + half * zi
    inner_w = half * wi
    frac = (torch.arange(res.xi_panels + 1, dtype=F64, device=z.device) / res.xi_panels) ** 2
    edges = tau + (xi_max[:, None] - tau) * frac[None, :]                    # [B,P+1]
    hw = (edges[:, 1:] - edges[:, :-1]) / 2
    mid = edges[:, :-1] + hw
    outer_x = (mid[:, :, None] + hw[:, :, None] * z[None, None, :]).reshape(xi_max.shape[0], -1)
    outer_w = (hw[:, :, None] * w[None, None, :]).reshape(xi_max.shape[0], -1)
    return inner_x, inner_w, outer_x, outer_w


def tail_conditional(lam, c, taus, d: int, res: Resolution = RES1, plan: Plan | None = None):
    """Method B: condition on x = k'u.

    W(1, x) = (1/2 pi i) int e^z det^{-1/2} (pi Q)^{-1/2} exp(-x^2/Q) dz is the (unnormalised) density of x;
    the tail is  int_tau^{xi_max} W / int_0^{xi_max} W  (both by Gauss-Legendre in x, no erfc anywhere).
    The support bound xi_max follows from Re(1/Q) >= 0.9 (z* - max(lam,0)) (checked on every node; in fact Re(1/Q) >= z* - max(lam,0)) so that
    exp(-x^2 Re(1/Q)) < e^-46 beyond it; it depends on the block only, never on the tiling.
    """
    lam, c = lam.to(F64), c.to(F64)
    B, K, r = c.shape
    plan = plan or _plan(lam, d, res)
    c2, b2 = _key_terms(c, r)
    w = (plan.coef.to(C128) * plan.omega)                # [B,N]
    out = torch.empty(B, K, len(taus), dtype=F64, device=lam.device)
    r_low = 0.9 * (plan.z_star - plan.lam_plus)                                   # [B]
    xi_max_block = torch.clamp(torch.sqrt(46.0 / torch.clamp(r_low, min=1e-30)), max=1.0)
    n_x = res.xi_inner_order + res.xi_panels * res.xi_order
    per_item = B * plan.n_nodes * (16 * 8 + 8 * 6 * n_x)
    tile = max(1, min(K, gpu.plan_tile(per_item, fraction=0.45)))
    guard = gpu.OomGuard("bingham-conditional", tile)
    start = 0
    while start < K:
        def run(size, start=start):
            stop = min(K, start + size)
            q = _resolvent_q(plan, c2[:, start:stop], b2[:, start:stop])      # [b,k,N] complex
            rr = 1.0 / q
            re_r, im_r = rr.real, rr.imag
            if bool((re_r.amin(dim=(1, 2)) < r_low * (1 - 1e-9)).any()):
                raise ContractError("Re(1/Q) fell below its lower bound; the x-support bound is invalid")
            phi = w[:, None, :] / torch.sqrt(math.pi * q)                      # [b,k,N]
            re_phi, im_phi = phi.real, phi.imag
            for ti, tau in enumerate(taus):
                xi_max = torch.maximum(xi_max_block, torch.full_like(xi_max_block, 1.5 * float(tau)))
                inner_x, inner_w, outer_x, outer_w = _xi_rule(float(tau), xi_max, res)

                def density(x2):                                               # x2 [b,1,1,m] -> [b,k,m]
                    e = torch.exp(-x2 * re_r[..., None])                       # [b,k,N,m]
                    ang = x2 * im_r[..., None]
                    val = e * (re_phi[..., None] * torch.cos(ang) + im_phi[..., None] * torch.sin(ang))
                    return val.sum(-2)

                x2_in = (inner_x * inner_x)[None, None, None, :].expand(B, 1, 1, -1)
                x2_out = (outer_x * outer_x)[:, None, None, :]
                inner = (density(x2_in) * inner_w).sum(-1)
                outer = (density(x2_out) * outer_w[:, None, :]).sum(-1)
                out[:, start:stop, ti] = outer / (inner + outer)
            return stop
        start = guard.run(run)
    return out


# ------------------------------------------------------------- equal-coefficient fast paths (P48 on GPU)
def _projections(keys, axes):
    """(a, b): |V'k| and |k - V V'k| normalised, as in rank8_integrators.projections (keys [K,d], axes [d,r])."""
    v = keys / torch.linalg.norm(keys, dim=1, keepdim=True)
    c = v @ axes
    a = torch.linalg.norm(c, dim=1)
    b = torch.linalg.norm(v - c @ axes.T, dim=1)
    norm = torch.hypot(a, b)
    return a / norm, b / norm


def _sphere_upper(z, dimension):
    p = 0.5 * S.betaincc(0.5, (dimension - 1) / 2.0, torch.clamp(z.abs(), max=1.0) ** 2)
    return torch.where(z >= 0, p, 1.0 - p)


def _density_scaled_radius(x, d, r, theta):
    t = x / d
    return torch.exp((r / 2.0 - 1.0) * torch.log(t) + ((d - r) / 2.0 - 1.0) * torch.log1p(-t)
                     - S.log_beta(torch.tensor(r / 2.0, dtype=F64, device=x.device),
                                  torch.tensor((d - r) / 2.0, dtype=F64, device=x.device)) - math.log(d) + theta * x)


def radial_equal(d: int, r: int, theta: float, a, b, taus, order: int):
    """Equal-coefficient Bingham tail by conditioning on the subspace energy (ported rank8_integrators.radial)."""
    cuts = (4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0, 512.0, 1024.0)
    x, wx = S.composite_legendre(order, 0.0, float(d), cuts)
    mass = wx * _density_scaled_radius(x, d, r, theta)
    norm = mass.sum()
    t = x / d                                                    # spread = 1
    ang, aw = S.gauss_jacobi(order, (r - 3) / 2.0, (r - 3) / 2.0)
    aw = aw / aw.sum()
    if bool((b < 2e-13).any()):
        raise ContractError("aligned key: the radial equal-coefficient path does not support |k_perp| ~ 0")
    answers = torch.empty(len(a), len(taus), dtype=F64, device=a.device)
    mean = torch.sqrt(t)[None, :, None] * ang[None, None, :] * a[:, None, None]       # [K,Nx,Nang]
    denom = b[:, None, None] * torch.sqrt(1.0 - t)[None, :, None]
    weight = (mass[:, None] * aw[None, :])                                            # [Nx,Nang]
    for j, tau in enumerate(taus):
        tail = _sphere_upper((float(tau) - mean) / denom, d - r) + _sphere_upper((float(tau) + mean) / denom, d - r)
        answers[:, j] = (weight[None] * tail).sum((1, 2)) / norm
    return answers


def _scaled_sphere_log_density(x, d):
    return (math.lgamma(d / 2.0) - math.lgamma((d - 1) / 2.0) - 0.5 * math.log(math.pi * d)
            + ((d - 3) / 2.0) * torch.log1p(-x * x / d))


def cone_coordinates_equal(d: int, r: int, theta: float, a, b, taus, order: int):
    """Independent equal-coefficient route: condition on the query coordinate and the fitted plane (ported)."""
    c = math.sqrt(d)
    normalizer = S.log_hyp1f1(r / 2.0, d / 2.0, torch.tensor(d * theta, dtype=F64, device=a.device))
    cuts = (2.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 32.0)
    z, zw = S.composite_legendre(order, -math.sqrt(d - 1.0), math.sqrt(d - 1.0),
                                 tuple(-v for v in reversed(cuts)) + (0.0,) + cuts)
    zdensity = torch.log(zw) + _scaled_sphere_log_density(z, d - 1)
    answers = torch.empty(len(a), len(taus), dtype=F64, device=a.device)
    for j, tau in enumerate(taus):
        x, xw = S.composite_legendre(order, float(tau) * c, c, cuts)
        residual = 1.0 - x * x / d
        tangent = torch.sqrt(d * residual / (d - 1))[:, None] * z[None, :]
        radius = residual[:, None] * (1.0 - z[None, :] ** 2 / (d - 1))
        moment = S.log_hyp1f1((r - 1) / 2.0, (d - 2) / 2.0, d * theta * radius)
        weight = ((torch.log(2 * xw) + _scaled_sphere_log_density(x, d))[:, None] + zdensity[None, :]
                  + moment - normalizer)
        value = weight[None] + theta * (a[:, None, None] * x[None, :, None] + b[:, None, None] * tangent[None]) ** 2
        answers[:, j] = torch.exp(torch.logsumexp(value.reshape(len(a), -1), dim=1))
    return answers
