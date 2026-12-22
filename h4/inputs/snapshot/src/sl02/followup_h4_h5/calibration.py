"""H4 calibration on the GPU: input columns, simplex-constrained least squares and final predictions.

Spec: 17번 §3 and specs/h4_h5/수치계산과_독립판정.md §2.  For one model and block the forecast of key k is a
non-negative weighted mean (weights sum to 1, ONE weight vector for all keys) of
    B  : x = (p0, e, g)           p0 = base prior, e = observed rate of the key, g = mean rate of the other keys
    C+ : x = (p0, e, g, t)        t  = pooled continuous tail estimate of the key
learned by minimising the image-count-weighted squared error against the held-out author fold
(5 author folds; columns are always computed from the OTHER four folds).  Ties between equally good
weight vectors are resolved by the minimum Euclidean norm.  The final forecast is
``q = ((x0*w0 + x1*w1) + x2*w2) + x3*w3`` (float64, separate operations, in this order) so that an
independent program can reproduce it bit for bit.  Everything numerical runs on the GPU.
"""
from __future__ import annotations

from itertools import combinations
from typing import Sequence

import numpy as np

from . import gpu
from .contracts import ALPHA, N_FOLDS, ContractError, IntegrityHold

TAIL_POWER = 4.0
TAIL_EXPONENT = 1.2
COLUMN_NAMES = {"B": ("p0", "e", "g"), "C+": ("p0", "e", "g", "t")}
_EPS64 = 2.0 ** -52
_NULL_BASIS: dict = {}


def _tensor(value, dtype=None):
    torch = gpu.require_cuda()
    dtype = dtype or torch.float64
    if isinstance(value, torch.Tensor):
        return value.to(device="cuda", dtype=dtype)
    return torch.as_tensor(np.asarray(value), dtype=dtype, device="cuda")


def _div(numerator, denominator):
    """IEEE correctly rounded float64 division.

    PyTorch multiplies by the reciprocal when the divisor is a CPU scalar (1 ulp off); a CUDA tensor divisor
    uses the true division kernel.  Exact rates c/n must be reproducible by any IEEE implementation.
    """
    torch = gpu.require_cuda()
    if not isinstance(denominator, torch.Tensor):
        denominator = torch.tensor(float(denominator), dtype=torch.float64, device="cuda")
    return torch.div(numerator.to(torch.float64), denominator.to(torch.float64))


# ----------------------------------------------------------------------------- columns
def _rates(counts, n: int):
    torch = gpu.require_cuda()
    c = _tensor(counts, torch.int64)
    if c.ndim != 1 or int(n) <= 0 or bool((c < 0).any()) or bool((c > n).any()):
        raise ContractError("counts must be a non-negative int vector bounded by n")
    k = c.shape[0]
    e = _div(c, float(n))
    g = _div(c.sum() - c, float((k - 1) * n))
    return e, g


def binary_columns(prior, counts, n: int):
    """Binary-condition columns ``(p0, e, g)``: e_k = c_k / n and g_k = (sum(c) - c_k) / ((K - 1) n).

    ``counts`` are integer event counts of the training images, ``n`` their number; ``prior`` (the base
    prediction p0) is passed through.  float64 division of exactly representable integers is correctly
    rounded, hence reproducible in any IEEE implementation.
    """
    e, g = _rates(counts, n)
    return _tensor(prior), e, g


def continuous_tail(ratios, *, power: float = TAIL_POWER, exponent: float = TAIL_EXPONENT) -> dict:
    """GPU port of ``pooled_key_tail.pooled_tails(ratios, [power], [exponent])[0]``.

    ``ratios[i, j]`` = |unit projection of image i on key j| / tau.  Scale s_j = (mean_i r_ij^p)^(1/p);
    t_k = fraction of all pairs (i, j != k) with r_ij (s_k / s_j)^exponent > 1 (strict).  A key with a
    non-positive scale is an error (``IntegrityHold``): t is never filled with another value.
    Returns ``{"t": f64[K], "scale": f64[K], "above": int64[K]}``.
    """
    torch = gpu.require_cuda()
    r = _tensor(ratios)
    if r.ndim != 2 or min(r.shape) < 2 or not bool(torch.isfinite(r).all()) or bool((r < 0).any()):
        raise ContractError("Expected a nonnegative finite image by key matrix")
    n, k = r.shape
    moment = (r ** power).mean(dim=0)
    bad = (moment <= 0) | ~torch.isfinite(moment)
    if bool(bad.any()):
        raise IntegrityHold("H4_DEGENERATE_SCALE",
                            "Every key requires a positive finite continuous scale; keys "
                            f"{[int(v) for v in torch.nonzero(bad).flatten().cpu().tolist()[:20]]} do not",
                            hypotheses=("H4",))
    log_scale = torch.log(moment) / power
    # cutoff[a, b]: threshold for donor key a when the target is key b
    cutoff = torch.exp((log_scale[:, None] - log_scale[None, :]) * exponent)
    ordered = torch.sort(r.T.contiguous(), dim=1).values
    above = n - torch.searchsorted(ordered, cutoff.contiguous(), right=True)
    above.fill_diagonal_(0)
    total = above.sum(dim=0)
    return {"t": _div(total, float(n * (k - 1))), "scale": torch.exp(log_scale), "above": total}


def projection_ratios(features, keys, tau: float):
    """ratio[i, j] = |unit_feature_i . unit_key_j| / tau in float64 (the continuous calibration input).

    ``features[N,d]`` (float32/float64, nonzero rows) and ``keys[K,d]`` are unit-normalised in float64 first
    (spec: 정밀도와_명부구성.md §1); the division by ``tau`` is the IEEE-rounded quotient.
    """
    torch = gpu.require_cuda()
    f, k = _tensor(features), _tensor(keys)
    if f.ndim != 2 or k.ndim != 2 or f.shape[1] != k.shape[1] or not 0 < tau < 1:
        raise ContractError("features [N,d], keys [K,d] and 0 < tau < 1 are required")
    norms = torch.linalg.norm(f, dim=1, keepdim=True)
    if not bool(torch.isfinite(f).all()) or bool((norms == 0).any()):
        raise ContractError("feature rows must be finite and nonzero")
    unit_f, unit_k = f / norms, k / torch.linalg.norm(k, dim=1, keepdim=True)
    return _div((unit_f @ unit_k.T).abs(), tau)


def boundary_agreement(ratios, events, *, tau: float | None = None, limit: int = 20) -> dict:
    """Compare ``ratio > 1`` with the official FP32 event bits over all image x key cells.

    Disagreements are reported (never repaired): the official bit stays the event.  With ``tau`` the
    disagreements are classified against the FP32 enclosure width 2^-11/tau of the scorer.
    """
    torch = gpu.require_cuda()
    r, ev = _tensor(ratios), _tensor(events, torch.bool)
    if r.shape != ev.shape:
        raise ContractError("ratios and events must have the same shape")
    diff = (r > 1.0) != ev
    count = int(diff.sum())
    rows = []
    max_gap = 0.0
    if count:
        idx = torch.nonzero(diff)
        gap = (r[diff] - 1.0).abs()
        max_gap = float(gap.max())
        for (i, j) in idx[:limit].cpu().tolist():
            rows.append({"row": i, "key": j, "ratio": float(r[i, j]), "official_bit": bool(ev[i, j])})
    bound = None if tau is None else float(2.0 ** -11 / tau)
    return {"cells": int(r.numel()), "mismatches": count, "first": rows, "max_abs_ratio_minus_one": max_gap,
            "fp32_enclosure_bound": bound,
            "all_within_fp32_bound": None if bound is None or not count else bool(max_gap <= bound)}


def fold_columns(events, folds, ratios=None, *, n_folds: int = N_FOLDS) -> dict:
    """Columns from the four training folds, held-out targets and sizes for every fold, plus all-image columns.

    events[N,K] bool, folds[N] int in [0, n_folds); ``ratios`` optional (continuous t).  Returns float64 CUDA
    tensors: ``train_e/train_g/train_t [F,K]`` (t only with ratios), ``target [F,K]`` (held-out rate),
    ``fold_sizes/train_sizes [F]`` (int64), ``full_e/full_g/full_t [K]``.
    """
    torch = gpu.require_cuda()
    ev, fo = _tensor(events, torch.bool), _tensor(folds, torch.int64)
    n, k = ev.shape
    if fo.shape != (n,) or int(fo.min()) < 0 or int(fo.max()) >= n_folds:
        raise ContractError("fold ids must lie in [0, n_folds)")
    sizes = torch.bincount(fo, minlength=n_folds)
    if bool((sizes == 0).any()):
        raise ContractError("every calibration fold needs at least one image")
    per_fold = torch.stack([ev[fo == f].sum(dim=0, dtype=torch.int64) for f in range(n_folds)])
    total = per_fold.sum(dim=0)
    train_counts, train_sizes = total[None] - per_fold, n - sizes
    out = {"fold_sizes": sizes, "train_sizes": train_sizes, "n_images": n, "held_out_counts": per_fold,
           "train_e": _div(train_counts, train_sizes[:, None]),
           "train_g": _div(train_counts.sum(dim=1, keepdim=True) - train_counts, ((k - 1) * train_sizes)[:, None]),
           "target": _div(per_fold, sizes[:, None])}
    out["full_e"], out["full_g"] = _rates(total, n)
    out["total_counts"] = total
    if ratios is not None:
        out.update(fold_tail_columns(ratios, folds, n_folds=n_folds))
    return out


def fold_tail_columns(ratios, folds, *, n_folds: int = N_FOLDS) -> dict:
    """Continuous t columns from the four training folds (``train_t [F,K]``) and from all images (``full_t``)."""
    torch = gpu.require_cuda()
    r, fo = _tensor(ratios), _tensor(folds, torch.int64)
    if r.ndim != 2 or fo.shape != (r.shape[0],):
        raise ContractError("ratios must be aligned with the fold ids")
    tail = continuous_tail(r)
    return {"train_t": torch.stack([continuous_tail(r[fo != f])["t"] for f in range(n_folds)]),
            "full_t": tail["t"], "full_scale": tail["scale"]}


# ------------------------------------------------------------------------ simplex solver
def _null_basis(size: int):
    torch = gpu.require_cuda()
    if size not in _NULL_BASIS:
        m = torch.eye(size, dtype=torch.float64, device="cuda")
        m[:, 0] = 1.0
        q, _ = torch.linalg.qr(m)
        _NULL_BASIS[size] = q[:, 1:].contiguous()
    return _NULL_BASIS[size]


def fit_simplex(X, y, omega, *, feasibility_tol: float = 1e-12, tie_rtol: float = 1e-13,
                kkt_tol: float = 1e-8) -> dict:
    """min ||sqrt(omega) (X w - y)||^2 over w >= 0, sum(w) = 1, batched over problems; ties -> minimal ||w||.

    X[P,R,p] float64 (CUDA), y[P,R] or [R], omega[P,R] or [R] non-negative row weights.  The solver enumerates
    every non-empty support (<= 15 for p <= 4); for each support the weighted least squares on the affine
    face sum(w) = 1 is solved in an orthonormal null-space parametrisation with a minimum-norm
    pseudo-inverse, so identical or collinear columns give the minimum-norm split.  Feasible candidates
    (all entries >= -feasibility_tol) compete on the residual objective; candidates within a relative
    ``tie_rtol`` of the best are ties and the smallest ||w||^2 wins.  The result is verified with the KKT
    conditions of the simplex problem.  Returned tensors (all CUDA): w[P,p], objective[P] (residual sum of
    squares of the final w), support[P,p], tie_count[P], kkt_ok[P], kkt_violation[P] (relative), rank[P],
    min_sv_ratio[P], duplicate_columns[P,p,p], candidates[P].
    """
    torch = gpu.require_cuda()
    X = _tensor(X)
    if X.ndim != 3:
        raise ContractError("X must have shape [problems, rows, columns]")
    P, R, p = X.shape
    y, omega = _tensor(y), _tensor(omega)
    if y.ndim == 1:
        y = y[None].expand(P, R)
    if omega.ndim == 1:
        omega = omega[None].expand(P, R)
    if y.shape != (P, R) or omega.shape != (P, R) or p < 1 or p > 6:
        raise ContractError("inconsistent solver shapes")
    if not (bool(torch.isfinite(X).all()) and bool(torch.isfinite(y).all()) and bool(torch.isfinite(omega).all())
            and bool((omega >= 0).all())):
        raise ContractError("X, y and omega must be finite and omega non-negative")
    root = torch.sqrt(omega)
    A = X * root[:, :, None]
    b = y * root
    energy = (b * b).sum(dim=1)
    candidate_w, candidate_f, candidate_ok = [], [], []
    for size in range(1, p + 1):
        subsets = torch.tensor(list(combinations(range(p), size)), dtype=torch.int64, device="cuda")
        count = subsets.shape[0]
        A_S = A[:, :, subsets]                                         # [P,R,C,s]
        if size == 1:
            w_S = torch.ones(P, count, 1, dtype=torch.float64, device="cuda")
        else:
            basis = _null_basis(size)                                  # [s, s-1]
            M = torch.einsum("prcs,st->prct", A_S, basis)
            r0 = b[:, :, None] - A_S.sum(dim=-1) / size
            Mb = M.permute(0, 2, 1, 3).reshape(P * count, R, size - 1)
            rb = r0.permute(0, 2, 1).reshape(P * count, R, 1)
            # Singular values at the rounding-noise level of the (differenced) columns are zero: without an
            # absolute floor identical columns would invert noise instead of giving the minimum-norm split.
            floor = 100.0 * _EPS64 * torch.sqrt((A_S * A_S).sum(dim=(1, 3))).reshape(P * count)
            z = (torch.linalg.pinv(Mb, atol=floor, rtol=torch.full_like(floor, max(R, size) * _EPS64))
                 @ rb).reshape(P, count, size - 1)
            w_S = 1.0 / size + z @ basis.T                             # [P,C,s]
        residual = b[:, :, None] - torch.einsum("prcs,pcs->prc", A_S, w_S)
        full = torch.zeros(P, count, p, dtype=torch.float64, device="cuda")
        full.scatter_(2, subsets[None].expand(P, count, size), w_S)
        candidate_w.append(full)
        candidate_f.append((residual * residual).sum(dim=1))
        candidate_ok.append(w_S.min(dim=2).values >= -feasibility_tol)
    W, F, OK = torch.cat(candidate_w, 1), torch.cat(candidate_f, 1), torch.cat(candidate_ok, 1)
    inf = torch.full_like(F, float("inf"))
    best = torch.where(OK, F, inf).min(dim=1).values
    threshold = best + tie_rtol * best + 1e-26 * energy
    ties = OK & (F <= threshold[:, None])
    norm2 = (W * W).sum(dim=2)
    pick = torch.where(ties, norm2, inf).argmin(dim=1)
    rows = torch.arange(P, device="cuda")
    w = torch.clamp(W[rows, pick], min=0.0)
    w = w / w.sum(dim=1, keepdim=True)
    resid = torch.einsum("prj,pj->pr", A, w) - b
    objective = (resid * resid).sum(dim=1)
    grad = 2.0 * torch.einsum("prj,pr->pj", A, resid)
    support = w > 0
    lam = (grad * support).sum(dim=1) / support.sum(dim=1)
    active = ((grad - lam[:, None]).abs() * support).amax(dim=1)
    inactive = (torch.clamp(lam[:, None] - grad, min=0.0) * ~support).amax(dim=1)
    scale = grad.abs().amax(dim=1) + 1e-300
    violation = torch.maximum(active, inactive) / scale
    sv = torch.linalg.svdvals(A)
    rank = (sv > sv[:, :1] * (max(R, p) * _EPS64)).sum(dim=1)
    duplicate = torch.stack([(A[:, :, i] == A[:, :, j]).all(dim=1) for i in range(p) for j in range(p)],
                            dim=1).reshape(P, p, p)
    duplicate = torch.triu(duplicate, diagonal=1)
    return {"w": w, "objective": objective, "support": support, "tie_count": ties.sum(dim=1),
            "kkt_ok": violation <= kkt_tol, "kkt_violation": violation, "rank": rank,
            "min_sv_ratio": sv[:, -1] / sv[:, 0], "duplicate_columns": duplicate,
            "candidates": OK.sum(dim=1)}


def final_prediction(x0, x1, x2, x3, w):
    """q = ((x0 w0 + x1 w1) + x2 w2) + x3 w3, float64, separate operations in exactly this order.

    ``x*`` broadcast against ``w[..., j:j+1]``.  The binary condition passes ``x3 = 0`` and ``w3 = 0``.
    """
    a = x0 * w[..., 0:1]
    b = x1 * w[..., 1:2]
    s = a + b
    c = x2 * w[..., 2:3]
    s = s + c
    d = x3 * w[..., 3:4]
    return s + d


# ---------------------------------------------------------------------------- H4 driver
def _design(priors, cols, names: Sequence[str], permute_t: bool = False):
    """X[P, F*K, p] for every (model, block) problem; rows are fold-major, key-minor."""
    torch = gpu.require_cuda()
    M, B, K = priors.shape
    F = cols["train_e"].shape[0]
    parts = [priors.reshape(M * B, 1, K).expand(M * B, F, K)]
    for name in names[1:]:
        arr = cols["train_" + name]
        if name == "t" and permute_t:
            arr = torch.roll(arr, shifts=1, dims=1)          # t_shift[k] = t[(k-1) mod K]
        parts.append(arr[None].expand(M * B, F, K))
    return torch.stack(parts, dim=-1).reshape(M * B, F * K, len(names))


def _solve(priors, cols, names, omega, y, permute_t=False):
    X = _design(priors, cols, names, permute_t)
    fit = fit_simplex(X, y, omega)
    M, B, _ = priors.shape
    return fit, fit["w"].reshape(M, B, len(names))


def _final(priors, cols, weights, names, permute_t=False):
    torch = gpu.require_cuda()
    M, B, K = priors.shape
    w = torch.zeros(M, B, 4, dtype=torch.float64, device="cuda")
    w[..., : len(names)] = weights
    zero = torch.zeros(K, dtype=torch.float64, device="cuda")
    t = zero
    if len(names) == 4:
        t = torch.roll(cols["full_t"], shifts=1, dims=0) if permute_t else cols["full_t"]
    q = final_prediction(priors, cols["full_e"][None, None], cols["full_g"][None, None], t[None, None], w)
    return w, q


def _diagnostic(fit, M, B, p):
    return {key: fit[key].reshape(M, B, *fit[key].shape[1:]) for key in
            ("objective", "kkt_ok", "kkt_violation", "tie_count", "support", "rank", "min_sv_ratio",
             "duplicate_columns", "candidates")}


def calibrate_h4(priors, ratios, events, folds, *, nominal_alpha: float = ALPHA, tau: float | None = None,
                 n_folds: int = N_FOLDS) -> dict:
    """Learn the B and C+ weight vectors and final forecasts for every model and block.

    ``priors[M,B,K]`` float64 base probabilities p0 (model x block x key); ``events[N,K]`` bool official bits of
    the calibration images; ``folds[N]`` author-fold ids; ``ratios[N,K]`` float64 (continuous projection / tau)
    or ``None`` for the binary condition alone.  The binary condition is computed from (priors, events,
    folds) only; ``ratios`` is touched only by the C+ branch and the permutation control.
    Returns CUDA tensors: ``weights[M,2,B,4]`` (cond 0 = B with w_t = 0, cond 1 = C+), ``q[M,2,B,K]``,
    ``q_perm[M,B,K]`` and ``weights_perm[M,B,4]`` (t shifted by one key position in training and prediction),
    ``b0[K]`` (the nominal constant), ``columns`` (fold-level inputs/targets/sizes for export), ``diagnostics``.
    """
    torch = gpu.require_cuda()
    p0 = _tensor(priors)
    if p0.ndim != 3 or not bool(torch.isfinite(p0).all()) or bool((p0 <= 0).any()) or bool((p0 >= 1).any()):
        raise ContractError("priors must be finite probabilities of shape [models, blocks, keys]")
    M, B, K = p0.shape
    cols = fold_columns(events, folds, None, n_folds=n_folds)
    if cols["train_e"].shape[1] != K:
        raise ContractError("priors and events disagree on the key axis")
    F = n_folds
    omega = torch.repeat_interleave(_div(cols["fold_sizes"], float(cols["n_images"] * K)), K)
    y = cols["target"].reshape(F * K)
    result = {"columns": {}, "diagnostics": {}}
    fit_b, w_b = _solve(p0, cols, COLUMN_NAMES["B"], omega, y)
    wB, qB = _final(p0, cols, w_b, COLUMN_NAMES["B"])
    weights = torch.zeros(M, 2, B, 4, dtype=torch.float64, device="cuda")
    q = torch.zeros(M, 2, B, K, dtype=torch.float64, device="cuda")
    weights[:, 0], q[:, 0] = wB, qB
    result["diagnostics"]["B"] = _diagnostic(fit_b, M, B, 3)
    boundary = None
    if ratios is not None:
        r = _tensor(ratios)
        if r.shape != (cols["n_images"], K):
            raise ContractError("ratios and events must have the same shape")
        boundary = boundary_agreement(r, events, tau=tau)
        cols.update(fold_tail_columns(r, folds, n_folds=n_folds))
        fit_c, w_c = _solve(p0, cols, COLUMN_NAMES["C+"], omega, y)
        wC, qC = _final(p0, cols, w_c, COLUMN_NAMES["C+"])
        weights[:, 1], q[:, 1] = wC, qC
        fit_p, w_p = _solve(p0, cols, COLUMN_NAMES["C+"], omega, y, permute_t=True)
        wP, qP = _final(p0, cols, w_p, COLUMN_NAMES["C+"], permute_t=True)
        result["diagnostics"]["C+"] = _diagnostic(fit_c, M, B, 4)
        result["diagnostics"]["perm"] = _diagnostic(fit_p, M, B, 4)
        result["q_perm"], result["weights_perm"] = qP, wP
    else:
        result["q_perm"] = result["weights_perm"] = None
    result.update({"weights": weights, "q": q, "b0": torch.full((K,), nominal_alpha, dtype=torch.float64,
                                                                device="cuda"),
                   "priors": p0, "omega": omega, "target_rows": y})
    result["columns"] = {**cols, "p0": p0}
    result["diagnostics"]["boundary"] = boundary
    result["diagnostics"]["scale_report"] = None if ratios is None else {
        "min_scale": float(cols["full_scale"].min()), "max_scale": float(cols["full_scale"].max()),
        "nonfinite_or_zero": 0}
    return result


def calibration_holds(result: dict, *, require_boundary_agreement: bool = True) -> list[dict]:
    """Reasons (possibly empty) why the calibration may not be used as H4 input; the caller decides."""
    torch = gpu.require_cuda()
    reasons = []
    for cond, diag in result["diagnostics"].items():
        if cond in ("boundary", "scale_report") or diag is None:
            continue
        bad = ~diag["kkt_ok"]
        if bool(bad.any()):
            reasons.append({"code": "H4_KKT", "condition": cond, "count": int(bad.sum()),
                            "worst": float(diag["kkt_violation"].max())})
    for name in ("q",):
        value = result[name]
        if not bool(torch.isfinite(value).all()) or bool((value < 0).any()) or bool((value > 1).any()):
            reasons.append({"code": "H4_FORECAST_RANGE", "condition": name})
    boundary = result["diagnostics"].get("boundary")
    if require_boundary_agreement and boundary and boundary["mismatches"]:
        reasons.append({"code": "H4_BOUNDARY_MISMATCH", "count": boundary["mismatches"],
                        "all_within_fp32_bound": boundary["all_within_fp32_bound"]})
    return reasons

def export_arrays(result: dict) -> dict:
    """Host float64/int64 arrays of a :func:`calibrate_h4` result for the reproduction package (file boundary).

    Shapes (M models, B blocks, K=192 keys, F=5 folds; key axis in ascending key-ID order):
    ``p0[M,B,K]``; ``train_e/train_g/train_t[F,K]`` fold training columns (from the other four folds);
    ``held_out_target[F,K]`` held-out observed rates; ``fold_sizes/train_sizes[F]``; ``fold_row_weight[F]`` =
    n_f / (N K); ``full_e/full_g/full_t[K]`` columns from all calibration images; ``weights[M,2,B,4]``
    (cond 0 = B with w_t = 0, 1 = C+); ``q[M,2,B,K]``; ``weights_perm[M,B,4]``, ``q_perm[M,B,K]``; ``b0[K]``.
    ``train_t/full_t/q_perm/weights_perm`` exist only when the continuous branch ran.
    """
    from .contracts import to_numpy
    cols = result["columns"]
    out = {"p0": cols["p0"], "train_e": cols["train_e"], "train_g": cols["train_g"],
           "held_out_target": cols["target"], "fold_sizes": cols["fold_sizes"], "train_sizes": cols["train_sizes"],
           "fold_row_weight": result["omega"].reshape(cols["fold_sizes"].shape[0], -1)[:, 0],
           "full_e": cols["full_e"], "full_g": cols["full_g"], "weights": result["weights"], "q": result["q"],
           "b0": result["b0"]}
    if "train_t" in cols:
        out.update(train_t=cols["train_t"], full_t=cols["full_t"], q_perm=result["q_perm"],
                   weights_perm=result["weights_perm"])
    return {name: to_numpy(value) for name, value in out.items()}
