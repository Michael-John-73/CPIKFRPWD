"""Batched GPU fits of the rank-r Bingham and low-rank ACG baselines (deterministic, exact normalisers).

Both negative log-likelihoods are convex in their parameters:

* Bingham   f(theta) = -theta.m + log Z(theta) + rho/2 |theta|^2   (log Z: exact Bromwich normaliser, gpu_bingham)
* ACG       f(h)     = 1/2 sum h + d/2 mean_i log(res_i + sum_j e^{-h_j} s_ij) + rho/2 |h|^2   (closed form)

so a bound-constrained projected Newton method with Armijo backtracking converges to the global optimum.
The old Monte-Carlo tilted-Gaussian normaliser (src/sl02/bingham_tilted.py) is replaced by the exact one; the result
dictionary records ``normalizer: "exact_bromwich"``.  Failed blocks are flagged and never defaulted.
"""
from __future__ import annotations

import math

import torch

from . import gpu
from . import gpu_bingham as GB
from .contracts import ContractError

F64 = torch.float64

DEFAULT_OPTIMIZER = {"maxiter": 250, "ftol": 1e-9, "gtol": 1e-5}


# ------------------------------------------------------------------------------- axes
def choose_axes(units, rank: int, *, orthonormal_tol: float = 1e-12):
    """Top-``rank`` eigen-directions of U'U/n ranked by |eigenvalue - 1/d| (largest first), for all blocks.

    units [B,N,D] float64 (rows are unit vectors).  For N < D the nonzero spectrum of U'U/n equals that of the
    N x N Gram matrix, so only a [B,N,N] eigenproblem is solved; for N >= D the D x D matrix is used directly.
    Returns ``axes [B,D,rank]``, ``eigenvalues [B,rank]`` and a ``null_space_ok [B]`` flag: False when (N < D) the
    rank-th selected eigenvalue does not exceed 2/D, i.e. when the zero eigenvalues of U'U/n (whose eigenvectors
    are arbitrary) would tie with the data axes - such a block must be held.
    """
    B, N, D = units.shape
    if not 1 <= rank < min(N, D):
        raise ContractError("rank must be in [1, min(N, d))")
    if N >= D:
        cov = units.transpose(1, 2) @ units / N
        vals, vecs = torch.linalg.eigh(cov)                                # ascending
        deviation = (vals - 1.0 / D).abs()
        order = torch.sort(deviation, dim=1, descending=True, stable=True).indices[:, :rank]
        sel_vals = torch.gather(vals, 1, order)
        axes = torch.gather(vecs, 2, order[:, None, :].expand(B, D, rank))
        null_ok = torch.ones(B, dtype=torch.bool, device=units.device)
    else:
        gram = units @ units.transpose(1, 2) / N
        vals, vecs = torch.linalg.eigh(gram)                               # ascending
        deviation = (vals - 1.0 / D).abs()
        order = torch.sort(deviation, dim=1, descending=True, stable=True).indices[:, :rank]
        sel_vals = torch.gather(vals, 1, order)                            # [B,rank]
        sel_vecs = torch.gather(vecs, 2, order[:, None, :].expand(B, N, rank))
        axes = units.transpose(1, 2) @ sel_vecs                            # [B,D,rank]
        determined = sel_vals > 1e-12                                      # a (numerically) zero eigenvalue has no axis
        axes = torch.where(determined[:, None, :], axes / torch.sqrt(N * torch.clamp(sel_vals, min=1e-12))[:, None, :],
                           torch.zeros_like(axes))
        null_ok = ((sel_vals - 1.0 / D).abs().amin(dim=1) > 1.0 / D) & determined.all(dim=1)
    pivot = axes.abs().argmax(dim=1)                                       # [B,rank]
    sign = torch.sign(torch.gather(axes, 1, pivot[:, None, :]))
    axes = axes * torch.where(sign == 0, torch.ones_like(sign), sign)
    gram_axes = axes.transpose(1, 2) @ axes - torch.eye(rank, dtype=F64, device=axes.device)
    violating = gram_axes.abs().amax(dim=(1, 2)) > orthonormal_tol
    if bool((violating & null_ok).any()):
        # re-orthonormalise well-determined blocks whose eigenvectors lost orthogonality (QR keeps leading directions)
        q, rmat = torch.linalg.qr(axes)
        sgn = torch.sign(torch.diagonal(rmat, dim1=1, dim2=2))
        q = q * torch.where(sgn == 0, torch.ones_like(sgn), sgn)[:, None, :]
        axes = torch.where((violating & null_ok)[:, None, None], q, axes)
    return axes, sel_vals, null_ok


# ---------------------------------------------------------------- projected Newton core
def _project(x, lo, hi):
    return torch.minimum(torch.maximum(x, lo), hi)


def projected_newton(value, value_grad_hess, x0, lo, hi, *, maxiter: int = 250, gtol: float = 1e-5,
                     tight: float = 1e-9, n_candidates: int = 14, sigma: float = 1e-4, progress=None):
    """Minimise a convex smooth function on a box, batched over blocks.

    value(x[b,M,r], idx[b]) -> f[b,M]   (idx: block indices of the rows of x)
    value_grad_hess(x[B,r]) -> (f[B], g[B,r], H[B,r,r]).
    Stops per block when the projected-gradient inf-norm is <= ``tight`` (<= ``gtol`` is the acceptance level).
    Candidates: the full projected Newton step first; only blocks that fail the Armijo test evaluate the shorter
    steps (alpha = 1/2, 1/4, ...) and projected steepest-descent steps.
    """
    x = x0.clone()
    B, r = x.shape
    dev = x.device
    alphas = (0.5 ** torch.arange(n_candidates, dtype=F64, device=dev))[None, :, None]     # [1,L,1]
    done = torch.zeros(B, dtype=torch.bool, device=dev)
    stalled = torch.zeros(B, dtype=torch.bool, device=dev)
    iterations = torch.zeros(B, dtype=torch.int64, device=dev)
    eye = torch.eye(r, dtype=F64, device=dev)[None]
    for it in range(maxiter):
        f, g, H = value_grad_hess(x)
        finite = torch.isfinite(f) & torch.isfinite(g).all(dim=1) & torch.isfinite(H).all(dim=(1, 2))
        stalled = stalled | ~finite                                       # non-finite model: block fails, never defaulted
        g = torch.where(finite[:, None], g, torch.zeros_like(g))
        H = torch.where(finite[:, None, None], H, eye.expand_as(H))
        f = torch.where(finite, f, torch.zeros_like(f))
        pg = (x - _project(x - g, lo, hi)).abs().amax(dim=1)
        done = done | (finite & (pg <= tight))
        active_rows = ~(done | stalled)
        if progress is not None:
            progress(it, int(done.sum().item()), B)
        if not bool(active_rows.any()):
            break
        eps = torch.clamp(pg, max=1e-2)[:, None]
        at_lo = (x <= lo + eps) & (g > 0)
        at_hi = (x >= hi - eps) & (g < 0)
        free = ~(at_lo | at_hi)
        mask = (free[:, :, None] & free[:, None, :]).to(F64)
        Hm = H * mask + eye * (~free).to(F64)[:, :, None]
        rhs = torch.where(free, -g, torch.zeros_like(g))
        direction = torch.linalg.solve(Hm + 1e-14 * eye, rhs[..., None])[..., 0]
        # coordinates in the eps-active set move along the (scaled) steepest-descent direction; the projection
        # puts them on their bound when the gradient points outward (Bertsekas' projected Newton)
        direction = torch.where(free, direction, -g)
        idx = torch.nonzero(active_rows).flatten()
        xa, ga, fa, da = x[idx], g[idx], f[idx], direction[idx]
        loa, hia = lo[idx], hi[idx]
        full = _project(xa + da, loa, hia)                                                # alpha = 1
        f_full = value(full[:, None, :], idx)[:, 0]
        noise = 1e-14 * (1.0 + fa.abs())                                                 # float64 noise floor of f
        ok_full = f_full <= fa + sigma * (ga * (full - xa)).sum(-1) + noise
        chosen = full.clone()
        f_new = f_full.clone()
        bad = torch.nonzero(~ok_full).flatten()
        if len(bad):
            xb, gb, fb, db = xa[bad], ga[bad], fa[bad], da[bad]
            lob, hib = loa[bad], hia[bad]
            cand_newton = _project(xb[:, None, :] + alphas[:, 1:] * db[:, None, :], lob[:, None, :], hib[:, None, :])
            scale = gb.abs().amax(dim=1, keepdim=True)[:, :, None] + 1e-30
            cand_grad = _project(xb[:, None, :] - alphas * gb[:, None, :] / scale, lob[:, None, :], hib[:, None, :])
            cands = torch.cat([cand_newton, cand_grad], dim=1)
            fc = value(cands, idx[bad])
            decrease = (gb[:, None, :] * (cands - xb[:, None, :])).sum(-1)
            ok = fc <= fb[:, None] + sigma * decrease + 1e-14 * (1.0 + fb.abs())[:, None]
            nL = cand_newton.shape[1]
            first = torch.where(ok[:, :nL], torch.arange(nL, device=dev)[None, :], torch.full((len(bad), nL), 10 ** 6, device=dev)).amin(dim=1)
            use_newton = first < 10 ** 6
            best = torch.where(torch.isfinite(fc), fc, torch.full_like(fc, float("inf"))).argmin(dim=1)
            pick = torch.where(use_newton, first, best)
            rows = torch.arange(len(bad), device=dev)
            chosen[bad] = cands[rows, pick]
            f_new[bad] = fc[rows, pick]
        improved = (f_new < fa - 1e-18 * (1 + fa.abs())) | ok_full
        for_bad = torch.zeros_like(ok_full)
        if len(bad):
            for_bad[bad] = use_newton
        improved = improved | for_bad
        upd_idx = idx[improved]
        x[upd_idx] = chosen[improved]
        iterations[upd_idx] += 1
        stalled[idx[~improved]] = True
    f, g, H = value_grad_hess(x)
    pg = (x - _project(x - g, lo, hi)).abs().amax(dim=1)
    return x, f, g, pg, iterations


def _bound_counts(x, lo, hi):
    return ((x - lo).abs() <= 1e-10 * (1 + hi - lo)).sum(1) + ((hi - x).abs() <= 1e-10 * (1 + hi - lo)).sum(1)


# --------------------------------------------------------------------------- Bingham
def bingham_statistics(units, axes, d: int):
    """m_j = mean_i (d (v_j.u_i)^2 - 1) per block: the sufficient statistic of the exponential family."""
    w = units @ axes                                                     # [B,N,r]
    return (d * w * w - 1.0).mean(dim=1)


def fit_bingham(units, axes, *, theta_bound: float = 0.35, ridge: float = 1e-3, optimizer: dict | None = None,
                resolution: GB.Resolution = GB.RES1, final_resolution: GB.Resolution = GB.RES2, progress=None):
    """Exact-normaliser projected-Newton fit of the single-component rank-r Bingham.  Returns a result dict."""
    D = axes.shape[1]
    return fit_bingham_statistics(bingham_statistics(units, axes, D), D, theta_bound=theta_bound, ridge=ridge,
                                  optimizer=optimizer, resolution=resolution, final_resolution=final_resolution,
                                  progress=progress)


def fit_bingham_statistics(m, D: int, *, theta_bound: float = 0.35, ridge: float = 1e-3, optimizer: dict | None = None,
                           resolution: GB.Resolution = GB.RES1, final_resolution: GB.Resolution = GB.RES2,
                           progress=None):
    """Same fit from the sufficient statistic m_j = mean_i (D (v_j.u_i)^2 - 1), m [B,r]."""
    opt = dict(DEFAULT_OPTIMIZER, **(optimizer or {}))
    B, r = m.shape
    lo = torch.full((B, r), -theta_bound, dtype=F64, device=m.device)
    hi = -lo

    def value(x, idx=None):                                               # x [b,M,r]
        Bm, M, _ = x.shape
        mm = m if idx is None else m[idx]
        logz, _, _ = GB.log_partition(x.reshape(-1, r), D, resolution, derivatives=False)
        logz = logz.reshape(Bm, M)
        return -(x * mm[:, None, :]).sum(-1) + logz + 0.5 * ridge * (x * x).sum(-1)

    def value_grad_hess(x):
        logz, g_lz, h_lz = GB.log_partition(x, D, resolution)
        f = -(x * m).sum(-1) + logz + 0.5 * ridge * (x * x).sum(-1)
        g = -m + g_lz + ridge * x
        H = h_lz + ridge * torch.eye(r, dtype=F64, device=x.device)[None]
        return f, g, H

    theta, f, g, pg, iterations = projected_newton(value, value_grad_hess, torch.zeros(B, r, dtype=F64, device=m.device),
                                                   lo, hi, maxiter=opt["maxiter"], gtol=opt["gtol"], progress=progress)
    # re-evaluate the final point with the finer contour resolution
    logz, g_lz, _ = GB.log_partition(theta, D, final_resolution)
    logz_coarse, _, _ = GB.log_partition(theta, D, resolution, derivatives=False)
    f_final = -(theta * m).sum(-1) + logz + 0.5 * ridge * (theta * theta).sum(-1)
    g_final = -m + g_lz + ridge * theta
    pg_final = (theta - _project(theta - g_final, lo, hi)).abs().amax(dim=1)
    converged = (pg_final <= opt["gtol"]) & torch.isfinite(f_final) & torch.isfinite(theta).all(dim=1)
    return {"model": "bingham", "normalizer": "exact_bromwich", "theta": theta, "beta": D * theta,
            "objective": f_final, "gradient": g_final, "projected_gradient_inf": pg_final,
            "iterations": iterations, "converged": converged, "at_bound": _bound_counts(theta, lo, hi),
            "normalizer_resolution_diff": (logz - logz_coarse).abs(),
            "statistics": m, "theta_bound": theta_bound, "ridge": ridge, "optimizer": opt,
            "resolution": [resolution.name, final_resolution.name]}


# -------------------------------------------------------------------------------- ACG
def acg_squares(units, axes):
    s2 = (units @ axes) ** 2                                              # [B,N,r]
    res = torch.clamp(1.0 - s2.sum(-1), min=0.0)                          # [B,N]
    return s2, res


def fit_acg(units, axes, *, shape_bound: float = math.log(4.0), ridge: float = 1e-3,
            optimizer: dict | None = None, progress=None):
    s2, res = acg_squares(units, axes)
    return fit_acg_squares(s2, res, axes.shape[1], shape_bound=shape_bound, ridge=ridge, optimizer=optimizer,
                           progress=progress)


def fit_acg_squares(s2, res, D: int, *, shape_bound: float = math.log(4.0), ridge: float = 1e-3,
                    optimizer: dict | None = None, progress=None):
    """Same fit from the data summary: s2 [B,N,r] squared axis projections and res [B,N] residual energies."""
    opt = dict(DEFAULT_OPTIMIZER, **(optimizer or {}))
    B, N, r = s2.shape
    lo = torch.full((B, r), -shape_bound, dtype=F64, device=s2.device)
    hi = -lo

    def terms(x, idx=None):                                               # x [b,M,r]
        s2b, resb = (s2, res) if idx is None else (s2[idx], res[idx])
        e = torch.exp(-x)[:, :, None, :] * s2b[:, None, :, :]             # [b,M,N,r]
        den = resb[:, None, :] + e.sum(-1)                                # [b,M,N]
        return e, den

    def value(x, idx=None):
        _, den = terms(x, idx)
        return 0.5 * x.sum(-1) + 0.5 * D * torch.log(den).mean(-1) + 0.5 * ridge * (x * x).sum(-1)

    def value_grad_hess(x):
        e, den = terms(x[:, None, :])
        e, den = e[:, 0], den[:, 0]                                       # [B,N,r], [B,N]
        p = e / den[..., None]
        f = 0.5 * x.sum(-1) + 0.5 * D * torch.log(den).mean(-1) + 0.5 * ridge * (x * x).sum(-1)
        g = 0.5 - 0.5 * D * p.mean(dim=1) + ridge * x
        H = 0.5 * D * (torch.diag_embed(p.mean(dim=1)) - torch.einsum("bni,bnj->bij", p, p) / p.shape[1])
        H = H + ridge * torch.eye(r, dtype=F64, device=x.device)[None]
        return f, g, H

    h, f, g, pg, iterations = projected_newton(value, value_grad_hess, torch.zeros(B, r, dtype=F64, device=s2.device),
                                               lo, hi, maxiter=opt["maxiter"], gtol=opt["gtol"], progress=progress)
    converged = (pg <= opt["gtol"]) & torch.isfinite(f) & torch.isfinite(h).all(dim=1)
    return {"model": "acg", "normalizer": "closed_form", "h": h, "objective": f, "gradient": g,
            "projected_gradient_inf": pg, "iterations": iterations, "converged": converged,
            "at_bound": _bound_counts(h, lo, hi), "shape_bound": shape_bound, "ridge": ridge, "optimizer": opt}
