"""Y05 numerics: per-block rank-8 Bingham/ACG priors p0 with cell-wise independent verification (GPU).

``fit_h4_priors`` fits both baselines on the 160 unit directions of every block and returns the 192 false-positive
probabilities  p0 = P(|k'u| > tau)  of each model.  Every one of the (blocks x 192) cells is computed by several
independent integrators at two resolutions each; the block is HOLD (p0 = NaN, reason recorded) when the largest
cell discrepancy exceeds the tolerance, a fit did not converge, an axis was not determined by the data, or any
probability is non-finite / outside (0,1) / non-monotone in tau.  Nothing is ever substituted for a held block.
"""
from __future__ import annotations

import math
import time

import torch

from . import gpu
from . import gpu_acg as GA
from . import gpu_bingham as GB
from . import fitting as FT
from .contracts import ContractError

F64 = torch.float64

DEFAULT_SPEC = {
    "rank": 8,
    "theta_bound": 0.35,
    "ridge": 1e-3,
    "shape_bound": math.log(4.0),
    "optimizer": {"maxiter": 250, "ftol": 1e-9, "gtol": 1e-5},
    "tolerance": 1e-10,
    "equal_coefficient_tol": 1e-12,
    "radial_spot_keys": 192,
    "p48_spot_blocks": 1,
}


def _spec(spec):
    merged = dict(DEFAULT_SPEC)
    if spec:
        unknown = set(spec) - set(DEFAULT_SPEC)
        if unknown:
            raise ContractError(f"unknown prior-fit spec fields: {sorted(unknown)}")
        merged.update(spec)
        merged["optimizer"] = dict(DEFAULT_SPEC["optimizer"], **spec.get("optimizer", {}))
    return merged


class _Timer:
    """Accumulates GPU wall time per named step (synchronised)."""

    def __init__(self):
        self.seconds: dict[str, float] = {}

    def run(self, name, fn):
        torch.cuda.synchronize()
        t0 = time.monotonic()
        out = fn()
        torch.cuda.synchronize()
        self.seconds[name] = self.seconds.get(name, 0.0) + time.monotonic() - t0
        return out


def _equal(coeff, tol):
    return (coeff.max(dim=1).values - coeff.min(dim=1).values) <= tol


def _verify_bingham(theta, c, keys_axes_proj, tau, d, spec, timer):
    """Return (p_primary [B,K], variants dict name -> [B,K], extras)."""
    lam = d * theta
    taus = [0.9 * tau, tau, 1.1 * tau]
    a1 = timer.run("bingham_slab_R1", lambda: GB.tail_slab(lam, c, taus, d, GB.RES1))
    variants = {"slab_R1": a1[:, :, 1]}
    mono = (a1[:, :, 0] > a1[:, :, 1]) & (a1[:, :, 1] > a1[:, :, 2])
    variants["slab_R2"] = timer.run("bingham_slab_R2", lambda: GB.tail_slab(lam, c, [tau], d, GB.RES2))[:, :, 0]
    variants["conditional_R1"] = timer.run("bingham_conditional_R1", lambda: GB.tail_conditional(lam, c, [tau], d, GB.RES1))[:, :, 0]
    variants["conditional_R2"] = timer.run("bingham_conditional_R2", lambda: GB.tail_conditional(lam, c, [tau], d, GB.RES2))[:, :, 0]
    equal_blocks = _equal(lam, spec["equal_coefficient_tol"] * d)
    extras = {"equal_blocks": equal_blocks, "monotone": mono}
    if bool(equal_blocks.any()):
        a_all, b_all = keys_axes_proj
        n_spot = min(spec["radial_spot_keys"], c.shape[1])
        for rank_in_equal, bi in enumerate(torch.nonzero(equal_blocks).flatten().tolist()):
            t_eq = float(theta[bi].mean())
            a, b = a_all[bi], b_all[bi]
            if rank_in_equal < spec["p48_spot_blocks"]:
                for order in (18, 24):
                    v = timer.run("bingham_cone", lambda: GB.cone_coordinates_equal(d, c.shape[2], t_eq, a, b, [tau], order))[:, 0]
                    variants.setdefault(f"cone_{order}", torch.full_like(variants["slab_R1"], float("nan")))[bi] = v
                sel = torch.nonzero(b[:n_spot] > 2e-13).flatten()          # the radial route refuses aligned keys
                for order in (20, 32):
                    v = timer.run("bingham_radial", lambda: GB.radial_equal(d, c.shape[2], t_eq, a[sel], b[sel], [tau], order))[:, 0]
                    store = variants.setdefault(f"radial_{order}", torch.full_like(variants["slab_R1"], float("nan")))
                    store[bi, sel] = v
    return variants["slab_R2"], variants, extras


def _verify_acg(h, c, keys_axes_proj, tau, d, spec, timer):
    taus = [0.9 * tau, tau, 1.1 * tau]
    c1 = timer.run("acg_craig_R1", lambda: GA.tail_craig(h, c, taus, d, GA.ARES1))
    variants = {"craig_R1": c1[:, :, 1]}
    mono = (c1[:, :, 0] > c1[:, :, 1]) & (c1[:, :, 1] > c1[:, :, 2])
    variants["craig_R2"] = timer.run("acg_craig_R2", lambda: GA.tail_craig(h, c, [tau], d, GA.ARES2))[:, :, 0]
    variants["gilpelaez_R1"] = timer.run("acg_gilpelaez_R1", lambda: GA.tail_gil_pelaez(h, c, [tau], d, GA.ARES1))[:, :, 0]
    variants["gilpelaez_R2"] = timer.run("acg_gilpelaez_R2", lambda: GA.tail_gil_pelaez(h, c, [tau], d, GA.ARES2))[:, :, 0]
    equal_blocks = _equal(h, spec["equal_coefficient_tol"] * max(1.0, spec["shape_bound"]))
    extras = {"equal_blocks": equal_blocks, "monotone": mono}
    if bool(equal_blocks.any()):
        a_all, b_all = keys_axes_proj
        n_spot = min(spec["radial_spot_keys"], c.shape[1])
        for rank_in_equal, bi in enumerate(torch.nonzero(equal_blocks).flatten().tolist()):
            h_eq = float(h[bi].mean())
            a, b = a_all[bi], b_all[bi]
            if rank_in_equal < spec["p48_spot_blocks"]:
                for order in (96, 144):
                    v = timer.run("acg_gaussian_form", lambda: GA.acg_gaussian_form_equal(d, c.shape[2], h_eq, a, b, [tau], order))[:, 0]
                    variants.setdefault(f"gaussian_form_{order}", torch.full_like(variants["craig_R1"], float("nan")))[bi] = v
                sel = torch.nonzero(b[:n_spot] > 2e-13).flatten()
                for order in (20, 32):
                    v = timer.run("acg_radial", lambda: GA.radial_equal_acg(d, c.shape[2], h_eq, a[sel], b[sel], [tau], order))[:, 0]
                    store = variants.setdefault(f"radial_{order}", torch.full_like(variants["craig_R1"], float("nan")))
                    store[bi, sel] = v
    return variants["craig_R2"], variants, extras


def _discrepancy(variants):
    stack = torch.stack(list(variants.values()), dim=0)                  # [V,B,K] (NaN where not computed)
    big = torch.where(torch.isnan(stack), torch.full_like(stack, float("-inf")), stack).amax(0)
    small = torch.where(torch.isnan(stack), torch.full_like(stack, float("inf")), stack).amin(0)
    return big - small


def _block_status(name, fit, null_ok, p, variants, extras, tol, b0, geometry):
    """Per-block status/records for one model on blocks [b0, b0 + B)."""
    B = p.shape[0]
    disc = _discrepancy(variants)
    finite = torch.isfinite(p).all(dim=1)
    in_range = ((p > 0) & (p < 1)).all(dim=1)
    disc_max, worst_key = disc.max(dim=1)
    geometry_ok = geometry["ok"]
    ok = (fit["converged"] & null_ok & geometry_ok & finite & in_range & (disc_max <= tol)
          & extras["monotone"].all(dim=1))
    records = []
    for i in range(B):
        reasons = []
        if not bool(geometry_ok[i]):
            reasons.append("geometry_check_failed")
        if not bool(fit["converged"][i]):
            reasons.append("fit_not_converged")
        if not bool(null_ok[i]):
            reasons.append("axes_not_determined_by_data")
        if not bool(finite[i]):
            reasons.append("nonfinite_probability")
        if bool(finite[i]) and not bool(in_range[i]):
            reasons.append("probability_outside_0_1")
        if bool(finite[i]) and float(disc_max[i]) > tol:
            reasons.append(f"integrator_disagreement_{float(disc_max[i]):.3e}_at_key_{int(worst_key[i])}")
        if not bool(extras["monotone"][i].all()):
            reasons.append("not_monotone_in_tau")
        records.append({
            "block": b0 + i, "status": "OK" if bool(ok[i]) else "HOLD", "reason": ";".join(reasons) or None,
            "max_cell_discrepancy": float(disc_max[i]), "worst_key": int(worst_key[i]),
            "geometry": {k: float(v[i]) if v.dtype.is_floating_point else bool(v[i]) for k, v in geometry.items()},
            "variants": sorted(k for k, v in variants.items() if not bool(torch.isnan(v[i]).all())),
            "equal_coefficients": bool(extras["equal_blocks"][i]),
            "fit": {k: (float(v[i]) if v.dtype.is_floating_point else int(v[i]) if v.dtype != torch.bool else bool(v[i]))
                    for k, v in fit.items() if isinstance(v, torch.Tensor) and v.ndim == 1},
        })
    return ok, records


def fit_h4_priors(unit_fit, keys, tau: float, spec: dict | None = None, progress=None):
    """Fit both models on every block and return verified p0.

    unit_fit [B,N,D] float64 CUDA unit directions, keys [K,D] float64 CUDA unit keys, tau = cos(angle) of the
    detector cone (the false-positive event is |k'u| > tau for a unit feature direction u).
    ``progress(done, total, note)`` is called after each tile of blocks.  Tile sizes follow the free VRAM and are
    halved on out-of-memory without stopping; results do not depend on the tiling (to ~1e-15).

    Returns a dict:  ``bingham`` / ``acg`` -> axes [B,D,r], coefficients [B,r] (theta / h), p0 [B,K] (NaN for HOLD
    blocks), eigenvalues, objective, ok [B];  ``validation`` -> per-block records (status OK/HOLD, reason, the
    maximum cell discrepancy and its key, the integrator variants used, fit and geometry diagnostics);
    ``hold_blocks`` -> blocks that must be reported as HOLD; ``timing_seconds``; ``events`` (OOM tile changes).
    """
    spec = _spec(spec)
    gpu.require_cuda()
    if unit_fit.dtype != F64 or keys.dtype != F64 or unit_fit.ndim != 3 or keys.ndim != 2:
        raise ContractError("unit_fit must be float64 [B,N,D] and keys float64 [K,D]")
    if not (unit_fit.is_cuda and keys.is_cuda):
        raise ContractError("inputs must reside on the CUDA device")
    B, N, D = unit_fit.shape
    K = keys.shape[0]
    r = spec["rank"]
    if not (bool(torch.isfinite(unit_fit).all()) and bool(torch.isfinite(keys).all())):
        raise ContractError("fit directions and keys must be finite")
    if bool((torch.linalg.norm(unit_fit, dim=2) - 1).abs().max() > 1e-7) or bool((torch.linalg.norm(keys, dim=1) - 1).abs().max() > 1e-7):
        raise ContractError("fit directions and keys must be unit vectors")
    if not 0 < tau < 1:
        raise ContractError("tau must lie in (0,1)")
    t_start = time.monotonic()
    timer = _Timer()
    result = {"tau": tau, "spec": spec, "n_blocks": B, "n_keys": K, "dimension": D,
              "bingham": {}, "acg": {}, "validation": {"bingham": [], "acg": []}, "events": []}
    per_block_bytes = N * D * 8 * 3 + K * r * 8 * 64 + D * r * 8 * 8
    tile = max(1, min(B, gpu.plan_tile(per_block_bytes, fraction=0.5)))
    guard = gpu.OomGuard("priors-blocks", tile, on_event=lambda e: result["events"].append(e))
    parts = {"bingham": [], "acg": []}
    start = 0
    while start < B:
        def run(size, start=start):
            stop = min(B, start + size)
            units = unit_fit[start:stop]
            axes, eig, null_ok = timer.run("choose_axes", lambda: FT.choose_axes(units, r))
            fit_b = timer.run("fit_bingham", lambda: FT.fit_bingham(units, axes, theta_bound=spec["theta_bound"], ridge=spec["ridge"], optimizer=spec["optimizer"]))
            fit_a = timer.run("fit_acg", lambda: FT.fit_acg(units, axes, shape_bound=spec["shape_bound"], ridge=spec["ridge"], optimizer=spec["optimizer"]))
            ortho = (axes.transpose(1, 2) @ axes - torch.eye(r, dtype=F64, device=axes.device)).abs().amax(dim=(1, 2))
            axes_ok = torch.isfinite(axes).all(dim=(1, 2)) & (ortho <= 1e-12)
            c = torch.einsum("kd,bdr->bkr", keys, axes)                  # [b,K,r] = V'k
            proj = (torch.linalg.norm(c, dim=2), torch.sqrt(torch.clamp(1 - (c * c).sum(-1), min=0.0)))
            # |V'k| and |k_perp| for unit keys (the P48 `projections` normalisation is a no-op for unit keys)
            nrm = torch.hypot(proj[0], proj[1])
            proj = (proj[0] / nrm, proj[1] / nrm)
            out = {}
            for name, fit, coeff, bound, verify in (("bingham", fit_b, fit_b["theta"], spec["theta_bound"], _verify_bingham),
                                                     ("acg", fit_a, fit_a["h"], spec["shape_bound"], _verify_acg)):
                p, variants, extras = verify(coeff, c, proj, tau, D, spec, timer)
                geometry = {"axes_orthonormality_max": ortho,
                            "coefficients_within_bound": (coeff.abs().amax(dim=1) <= bound * (1 + 1e-12)),
                            "ok": axes_ok & (coeff.abs().amax(dim=1) <= bound * (1 + 1e-12)) & torch.isfinite(coeff).all(dim=1)}
                if name == "bingham":
                    geometry["normalizer_resolution_diff"] = fit["normalizer_resolution_diff"]
                    geometry["ok"] = geometry["ok"] & (fit["normalizer_resolution_diff"] <= 1e-9)
                ok, records = _block_status(name, fit, null_ok, p, variants, extras, spec["tolerance"], start, geometry)
                p = torch.where(ok[:, None], p, torch.full_like(p, float("nan")))
                out[name] = {"axes": axes, "coefficients": coeff, "p0": p, "records": records, "eigenvalues": eig,
                             "objective": fit["objective"], "ok": ok}
            return stop, out
        stop, out = guard.run(run)
        for name in ("bingham", "acg"):
            parts[name].append(out[name])
        start = stop
        if progress is not None:
            progress(stop, B, f"blocks {stop}/{B} fitted and verified")
    for name in ("bingham", "acg"):
        cat = lambda key: torch.cat([p[key] for p in parts[name]], dim=0)
        result[name] = {"axes": cat("axes"), "coefficients": cat("coefficients"), "p0": cat("p0"),
                        "eigenvalues": cat("eigenvalues"), "objective": cat("objective"), "ok": cat("ok")}
        result["validation"][name] = [rec for p in parts[name] for rec in p["records"]]
    result["hold_blocks"] = {name: [r["block"] for r in result["validation"][name] if r["status"] == "HOLD"]
                             for name in ("bingham", "acg")}
    result["seconds"] = time.monotonic() - t_start
    result["timing_seconds"] = dict(timer.seconds)
    result["note"] = ("p0 is NaN for HOLD blocks; the caller must report them and must not substitute any value. "
                      "Normaliser: exact Bromwich (Bingham), closed form (ACG).")
    return result
