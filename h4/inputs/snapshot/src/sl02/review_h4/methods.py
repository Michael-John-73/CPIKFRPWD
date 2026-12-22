"""CUDA calibration controls for the reviewer study (no evaluation data).

Rows are calibration images. Keys are columns in ascending panel order. The
five training splits, full calibration inputs and fitted weights are kept
separate. As in H4, the author penalty uses the full calibration sample.
Training loss cannot serve as an out-of-sample performance estimate.
"""
from __future__ import annotations

import math
from numbers import Integral

import numpy as np
import torch

from ..followup_h4_h5 import calibration as cal
from ..followup_h4_h5 import gpu, gpu_special, precision
from ..followup_h4_h5.contracts import ALPHA, N_FOLDS

NAMES = ("B", "S0", "S1", "M0", "M1", "T0", "T1", "Tiso", "Tshift")


def _require(ok, reason: str) -> None:
    if not bool(ok):
        raise ValueError(reason)


def _pava_leave_one_out(scales: torch.Tensor, counts: torch.Tensor, sizes: torch.Tensor) -> torch.Tensor:
    """Weighted PAVA with one target key omitted in each row of each split.

    All donors use the same number of pictures within a split. Tied scales
    form indivisible initial blocks. Integer sums and cross products make
    decisions independent of donor order within ties. Interpolate on the
    original scale, clamping queries outside the donor support to endpoints.
    """
    f, k = scales.shape
    targets = torch.arange(k, device=scales.device)[None, :, None]
    order = torch.argsort(scales, dim=1, stable=True)[:, None, :].expand(f, k, k)
    donor = order[order != targets].reshape(f, k, k - 1)
    x = torch.gather(scales[:, None, :].expand(f, k, k), 2, donor)
    y = torch.gather(counts[:, None, :].expand(f, k, k), 2, donor)
    ones = torch.ones_like(y)
    boundary = torch.ones_like(y, dtype=torch.bool)
    boundary[:, :, 1:] = x[:, :, 1:] != x[:, :, :-1]
    for _ in range(k):
        block = boundary.long().cumsum(dim=2) - 1
        sums = torch.zeros_like(y).scatter_add_(2, block, y).gather(2, block)
        mass = torch.zeros_like(y).scatter_add_(2, block, ones).gather(2, block)
        # Merge each maximal run of strictly descending adjacent block means.
        bad = sums[:, :, :-1] * mass[:, :, 1:] > sums[:, :, 1:] * mass[:, :, :-1]
        if not bool(bad.any()):
            break
        boundary[:, :, 1:] &= ~bad
    else:
        raise ArithmeticError("PAVA did not converge")
    fitted = sums.double() / (mass * sizes[:, None, None]).double()
    query = scales.unsqueeze(-1).contiguous()
    hi = torch.searchsorted(x, query, right=False).clamp(max=k - 2)
    lo = (hi - 1).clamp(min=0)
    # At the right endpoint use the last fitted value, including ties.
    lo = torch.where(query >= x[:, :, -1:], hi, lo)
    x0, x1 = x.gather(2, lo), x.gather(2, hi)
    y0, y1 = fitted.gather(2, lo), fitted.gather(2, hi)
    fraction = (query - x0) / torch.where(x1 > x0, x1 - x0, torch.ones_like(x0))
    return torch.where(query == x1, y1, y0 + fraction.clamp(0, 1) * (y1 - y0)).squeeze(-1)


def _controls(z, ev, fo, tau: float, dimension: int, signed: bool) -> dict[str, torch.Tensor]:
    """Compute each calibration input from its own training rows only."""
    cols = cal.fold_columns(ev, fo)
    counts = torch.cat((cols["total_counts"] - cols["held_out_counts"], cols["total_counts"][None]))
    sizes = torch.cat((cols["train_sizes"], cols["fold_sizes"].sum()[None]))
    scales, tails = [], []
    for fold in range(N_FOLDS + 1):
        sub = z[fo != fold] if fold < N_FOLDS else z
        n, k = sub.shape
        tail = cal.continuous_tail(sub)
        scales.append(tail["scale"])
        tails.append(tail["t"])
        # Count the full empirical survival once, then remove the target.
        a = tail["scale"].pow(cal.TAIL_EXPONENT)
        ordered = torch.sort((sub / a).flatten()).values
        total = n * k - torch.searchsorted(ordered, torch.ones_like(a) / a, right=True)
        _require(torch.equal(total - counts[fold], tail["above"]), "Pooled survival count identity failed")
        null = cal.continuous_tail(sub, exponent=0.0)
        _require(torch.equal(null["above"], counts[fold].sum() - counts[fold]), "Gamma-zero control failed")

    scale = torch.stack(scales)
    side = 0.5 if signed else 1.0
    s0 = (side * 3.0 / (dimension * (dimension + 2.0))) ** 0.25 / tau
    spherical = side * gpu_special.sphere_tail(tau * (s0 / scale).pow(cal.TAIL_EXPONENT), dimension)
    monotone = _pava_leave_one_out(scale, counts, sizes)
    for name, values in (("s", spherical), ("m", monotone), ("t", torch.stack(tails)), ("scale", scale)):
        _require(torch.isfinite(values).all(), f"Non-finite {name} column")
        cols["train_" + name], cols["full_" + name] = values[:-1], values[-1]
    return cols


def _certificate(x, y, omega, solution) -> torch.Tensor:
    """Simplex KKT gap, with a roundoff allowance for near-zero gradients."""
    w = solution["w"]
    _require(torch.isfinite(w).all() & (w >= 0).all() & ((w.sum(1) - 1).abs() <= 1e-12).all(),
             "Infeasible simplex solution")
    r = (x * w[:, None, :]).sum(dim=2) - y
    grad = 2 * (x * (omega * r)[:, :, None]).sum(1)
    # For a feasible w the variational gap is zero iff it is optimal.
    gap = (grad * w).sum(1) - grad.amin(1)
    magnitude = x.abs().amax(2)
    roundoff = (omega * magnitude * (magnitude + y.abs())).sum(dim=1) * (128 * torch.finfo(x.dtype).eps)
    _require((gap <= 1e-8 * grad.abs().amax(1) + roundoff).all(), "Simplex optimality check failed")
    _require(torch.allclose((omega * r.square()).sum(1), solution["objective"], rtol=1e-9, atol=1e-24),
             "Least squares objective mismatch")
    return gap.clamp(min=0)


def _fit_rules(priors, cols, residuals, penalty: float) -> dict[str, torch.Tensor]:
    """Run the same simplex solver on every model/block and all controls."""
    m, b, k = priors.shape
    p = m * b
    n = cols["n_images"]
    omega = torch.repeat_interleave(cal._div(cols["fold_sizes"], float(n * k)), k)
    y = cols["target"].reshape(-1).expand(p, -1)
    trace = residuals.square().sum()
    iso = torch.eye(k, device=priors.device, dtype=priors.dtype) * (trace / k).sqrt()
    _require(torch.allclose(iso.square().sum(), trace, rtol=1e-12, atol=1e-20), "Trace mismatch")
    factor = penalty / (n * ALPHA**2)
    out = {field: [] for field in ("q", "weights", "objective", "penalty_loss", "kkt_gap", "tie_count")}
    for name in NAMES:
        shifted = name == "Tshift"
        names = cal.COLUMN_NAMES["B" if name == "B" else "C+"]
        branch = cols if name == "B" else {
            **cols, "train_t": cols["train_" + name[0].lower()], "full_t": cols["full_" + name[0].lower()]}
        x = cal._design(priors, branch, names, permute_t=shifted)
        target, weight = y, omega
        reg = name in ("S1", "M1", "T1", "Tiso", "Tshift")
        if reg:
            matrix = iso if name == "Tiso" else residuals
            tail = branch["full_t"].roll(1) if shifted else branch["full_t"]
            full = torch.stack((priors, cols["full_e"].expand_as(priors), cols["full_g"].expand_as(priors),
                                tail.expand_as(priors)), dim=-1)
            anchor = out["q"][0].reshape(p, k)
            penalty_rows = (-2.0 / k) * torch.einsum("gk,pki->pgi", matrix, full.view(p, k, 4))
            x = torch.cat((x, penalty_rows), dim=1)
            target = torch.cat((y, (-2.0 / k) * (anchor @ matrix.T)), dim=1)
            weight = torch.cat((omega, omega.new_full((matrix.shape[0],), factor)))
        solved = cal.fit_simplex(x, target, weight)
        gap = _certificate(x, target, weight, solved)
        w, q = cal._final(priors, branch, solved["w"].view(m, b, len(names)), names, permute_t=shifted)
        _require(torch.isfinite(q).all() & (q >= 0).all() & (q <= 1).all(), f"{name} forecast outside [0,1]")
        penalty_loss = torch.zeros_like(gap)
        if reg:
            v = (q.reshape(p, k) - anchor) @ matrix.T
            penalty_loss = factor * ((2.0 / k) * v).square().sum(1)
            # Reconstruct the objective separately from the augmented rows.
            err = (x[:, :y.shape[1]] * solved["w"][:, None, :]).sum(-1) - y
            recon = (omega * err.square()).sum(1) + penalty_loss
            _require(torch.allclose(recon, solved["objective"], atol=1e-23, rtol=1e-9),
                     f"{name} author penalty mismatch")
        out["q"].append(q)
        out["weights"].append(w)
        out["penalty_loss"].append(penalty_loss.view(m, b))
        out["kkt_gap"].append(gap.view(m, b))
        for field in ("objective", "tie_count"):
            out[field].append(solved[field].view(m, b))
    result = {field: torch.stack(values) for field, values in out.items()}
    _require((result["objective"] <= result["objective"][0] * (1 + 1e-10) + 1e-23).all(),
             "Nested training objective exceeds feasible binary objective")
    return result


@torch.no_grad()
def fit(z: np.ndarray, events: np.ndarray, authors: np.ndarray, folds: np.ndarray, priors: np.ndarray,
        *, tau: float, dimension: int, penalty: float = 0.016, signed: bool = False) -> dict[str, np.ndarray]:
    """Fit B, seven score variants including Tiso, and the shifted control.

    z and events have shape [calibration pictures, keys]. For signed=True,
    z is the nonnegative part of the signed projection divided by tau.
    Priors [models, blocks, keys] must be fixed without evaluation data.
    q and weights have axes [rule, model, block, key or mixture component].
    """
    gpu.require_cuda()
    z, events, authors, folds, priors = map(np.asarray, (z, events, authors, folds, priors))
    _require(z.dtype.kind == "f" and z.ndim == 2 and z.shape[0] >= N_FOLDS and z.shape[1] >= 2,
             "Require floating projection ratios [n>=5, k>=2]")
    n, k = z.shape
    _require(events.dtype == np.bool_ and events.shape == z.shape, "Expected aligned boolean events")
    _require(authors.shape == folds.shape == (n,) and authors.dtype.kind in "iu" and folds.dtype.kind in "iu",
             "Expected integer author and fold ids per row")
    _require(priors.ndim == 3 and min(priors.shape) > 0 and priors.shape[-1] == k and priors.dtype.kind == "f",
             "Expected floating priors [models, blocks, keys]")
    _require(isinstance(dimension, Integral) and dimension >= 2 and math.isfinite(tau) and 0 < tau < 1,
             "Invalid dimension or cutoff")
    _require(isinstance(signed, (bool, np.bool_)), "signed must be boolean")
    _require(math.isfinite(penalty) and penalty > 0, "A positive penalty is required for the paired rules")
    mapping = {}
    for a, f in zip(authors.tolist(), folds.tolist()):
        _require(mapping.setdefault(a, f) == f, "Calibration author assigned to multiple folds")
    _require(set(mapping.values()) == set(range(N_FOLDS)), "Five occupied folds numbered 0 through 4 required")

    def cuda(arr, dtype):
        return torch.as_tensor(np.ascontiguousarray(arr), dtype=dtype, device="cuda")

    z, ev, fo, prior = (cuda(z, torch.float64), cuda(events, torch.bool), cuda(folds, torch.long),
                        cuda(priors, torch.float64))
    _require(torch.equal(z > 1, ev), "Official event and strict ratio threshold mismatch")
    _require((torch.isfinite(prior) & (prior >= 0) & (prior <= 1)).all(), "Invalid prior probability")
    cols = _controls(z, ev, fo, float(tau), int(dimension), signed)
    index = precision.build_cluster_index([f"{a:020d}" for a in authors.tolist()], ev)
    residuals = index.group_counts.double() - index.sizes[:, None] * cols["full_e"]
    result = _fit_rules(prior, cols, residuals, float(penalty))
    result.update({key: value for key, value in cols.items() if key.startswith(("train_", "full_"))})
    return {"names": np.array(NAMES), **{key: value.cpu().numpy() for key, value in result.items()}}
