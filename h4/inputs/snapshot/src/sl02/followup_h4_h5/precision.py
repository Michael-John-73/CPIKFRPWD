"""Y02 on the GPU: author-cluster precision simulation on the two historical rosters and the sample-size rule.

Spec: specs/h4_h5/정밀도와_명부구성.md §2 and 17번 §5.  For each reference roster v (1 = X, 2 = H3) and each
candidate size n the sampling error of the H4 and H5 summaries is estimated with 10,000 author-cluster
resamples of the *finished* 50,000-image roster, compared with the full-roster value.

Random numbers (deviation from the spec text, forced by the GPU-only rule: NumPy PCG64/SeedSequence is replaced by
the stateless counter RNG of ``gpu_rng``).  Replicate ``rep`` of (v, n) owns two streams:
    CounterRng(741205, v, n, rep, "draw")  counter d      -> author draw d = bits(53) % G   (G = authors, ascending id)
    CounterRng(741205, v, n, rep, "perm")  counter s      -> key of row slot s of the overflowing author
Authors are drawn with replacement until the cumulative number of rows reaches n; all rows of a drawn author
move together; a group that fills n exactly is kept whole; the group that would overflow is truncated by
taking the ``need`` rows with the smallest permutation keys.  Results depend only on (v, n, rep): tiling, number
of workers and resumption cannot change a single count.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from . import gpu
from .calibration import calibrate_h4, calibration_holds
from .contracts import (BOOTSTRAP_REPS, H4_N_CANDIDATES, H4_PRECISION_LIMIT, H5_PRECISION_LIMIT, MAX_PER_AUTHOR,
                        N_FOLDS, N_KEYS, PROTOCOL_ID, TOP_K, ContractError, IntegrityHold, array_digest,
                        hash_order_key, ordered_ids_digest, sha256_bytes)
from .gpu_rng import CounterRng

SEED_BASE = 741205
N_CALIBRATION = 9000
_GAMMA = 0x9E3779B97F4A7C15
_MASK = (1 << 64) - 1


def _signed(value: int) -> int:
    value &= _MASK
    return value - (1 << 64) if value >= (1 << 63) else value


def _tensor(value, dtype=None):
    torch = gpu.require_cuda()
    dtype = dtype or torch.float64
    if isinstance(value, torch.Tensor):
        return value.to(device="cuda", dtype=dtype)
    return torch.as_tensor(np.asarray(value), dtype=dtype, device="cuda")


# --------------------------------------------------------------------- calibration rows
def _normalized(author: str) -> str:
    return str(author).strip().rstrip("/").casefold()


def select_calibration_rows(author_groups: Sequence[str], image_ids: Sequence[str], protocol_id: str = PROTOCOL_ID,
                            max_per_author: int = MAX_PER_AUTHOR, n_rows: int = N_CALIBRATION) -> list[int]:
    """Row indices of the first ``n_rows`` calibration images in registered order (control-plane ordering).

    Authors in hash order of ('author', normalized id); within an author images in hash order of ('image',
    image id), at most ``max_per_author`` each; the concatenation is cut at ``n_rows``.
    """
    if len(author_groups) != len(image_ids):
        raise ContractError("author groups and image IDs must align")
    by_author: dict[str, list[int]] = {}
    for row, author in enumerate(author_groups):
        by_author.setdefault(_normalized(author), []).append(row)
    selected: list[int] = []
    for author in sorted(by_author, key=lambda a: hash_order_key(protocol_id, "author", a)):
        rows = sorted(by_author[author], key=lambda r: hash_order_key(protocol_id, "image", str(image_ids[r]).lower()))
        selected.extend(rows[:max_per_author])
        if len(selected) >= n_rows:
            return selected[:n_rows]
    raise IntegrityHold("Y02_CALIBRATION_POOL_TOO_SMALL",
                        f"only {len(selected)} images are available under the author cap, {n_rows} are required",
                        hypotheses=("H4",))


def assign_folds(authors: Sequence[str], protocol_id: str = PROTOCOL_ID, n_folds: int = N_FOLDS) -> list[int]:
    """Whole authors into folds: next author (hash order of 'fold-author') goes to the fold with the largest
    relative deficit against its target size (integer cross-multiplication); ties by fold id.

    ``authors[i]`` is the author of calibration row i; returns the fold id of every row.
    """
    n = len(authors)
    normalized = [_normalized(a) for a in authors]
    members: dict[str, list[int]] = {}
    for row, author in enumerate(normalized):
        members.setdefault(author, []).append(row)
    target = [n // n_folds + (1 if f < n % n_folds else 0) for f in range(n_folds)]
    filled = [0] * n_folds
    fold_of = [0] * n
    for author in sorted(members, key=lambda a: hash_order_key(protocol_id, "fold-author", a)):
        best = 0
        for f in range(1, n_folds):
            # deficit_f / target_f > deficit_best / target_best  <=>  cross products (all targets positive)
            if (target[f] - filled[f]) * target[best] > (target[best] - filled[best]) * target[f]:
                best = f
        for row in members[author]:
            fold_of[row] = best
        filled[best] += len(members[author])
    return fold_of


# ------------------------------------------------------------------------ cluster index
@dataclass
class ClusterIndex:
    """Author-sorted view of one finished roster (all tensors on the GPU)."""
    authors: list
    sizes: object            # int64 [G]
    starts: object           # int64 [G]
    group_counts: object     # float32 [G, K] exact small integers
    events_sorted: object    # bool [N, K], rows ordered by (author, original position)
    row_order: object        # int64 [N] original row of each sorted row
    max_size: int
    n_rows: int

    @property
    def n_authors(self) -> int:
        return len(self.authors)


def build_cluster_index(author_groups: Sequence[str], events) -> ClusterIndex:
    torch = gpu.require_cuda()
    ev = _tensor(events, torch.bool)
    n, k = ev.shape
    if len(author_groups) != n:
        raise ContractError("author groups must align with the event rows")
    names = sorted({_normalized(a) for a in author_groups})
    position = {a: i for i, a in enumerate(names)}
    row_author = torch.as_tensor([position[_normalized(a)] for a in author_groups], dtype=torch.int64, device="cuda")
    order = torch.argsort(row_author, stable=True)
    sizes = torch.bincount(row_author, minlength=len(names))
    starts = torch.cumsum(sizes, dim=0) - sizes
    sorted_events = ev[order]
    running = torch.cat([torch.zeros(1, k, dtype=torch.int32, device="cuda"),
                         torch.cumsum(sorted_events.to(torch.int32), dim=0, dtype=torch.int32)], dim=0)
    group_counts = (running[starts + sizes] - running[starts]).to(torch.float32)
    return ClusterIndex(names, sizes, starts, group_counts, sorted_events, order, int(sizes.max()), n)


def stream_bases(v: int, n: int, reps: Sequence[int], stream: str):
    """int64[R] additive stream constants of CounterRng(741205, v, n, rep, stream) for each replicate."""
    torch = gpu.require_cuda()
    return torch.as_tensor([_signed(CounterRng(SEED_BASE, v, n, int(r), stream).key + _GAMMA) for r in reps],
                           dtype=torch.int64, device="cuda")


def _mix(x):
    """SplitMix64 finalizer on int64 tensors (identical to gpu_rng; the test pins them together)."""
    def lshr(v, k):
        return (v >> k) & ((1 << (64 - k)) - 1)
    x = (x ^ lshr(x, 30)) * _signed(0xBF58476D1CE4E5B9)
    x = (x ^ lshr(x, 27)) * _signed(0x94D049BB133111EB)
    return x ^ lshr(x, 31)


def _bits53(base, counter):
    """53 random bits of (stream base [R,1], counter [R or 1, M]) as int64."""
    return (_mix(counter * _signed(_GAMMA) + base) >> 11) & ((1 << 53) - 1)


def author_draws(index: ClusterIndex, base, count: int):
    """Author indices of draw positions 0..count-1 for every replicate stream: int64 [R, count]."""
    torch = gpu.require_cuda()
    counter = torch.arange(count, dtype=torch.int64, device="cuda")[None, :]
    return _bits53(base[:, None], counter) % index.n_authors


def permutation_keys(index: ClusterIndex, base):
    """float64 [R, max_size] keys of row slots 0..max_size-1 for the overflow-truncation permutation."""
    torch = gpu.require_cuda()
    counter = torch.arange(index.max_size, dtype=torch.int64, device="cuda")[None, :]
    return (_bits53(base[:, None], counter).to(torch.float64) + 0.5) / float(1 << 53)


def counts_from_draws(index: ClusterIndex, draws, n: int, perm_keys):
    """Per-key event counts of the clustered samples defined by ``draws`` (int64 [R, D] author indices).

    Walks each replicate's draw sequence until the cumulative row count reaches ``n``.  Groups before the
    reaching group are kept whole; the reaching group is kept whole when it fills ``n`` exactly, otherwise it
    is truncated to the ``need`` rows with the smallest ``perm_keys`` (float64 [R, max_size], by slot).
    Returns int64 [R, K] (exact integers from a float32 multiplicity GEMM) and int64 [R] rows used (== n).
    """
    torch = gpu.require_cuda()
    R, D = draws.shape
    sizes = index.sizes[draws]
    cum = torch.cumsum(sizes, dim=1)
    if bool((cum[:, -1] < n).any()):
        raise ContractError("not enough draws to reach the requested sample size")
    first = (cum < n).sum(dim=1)                                   # position that reaches or overflows n
    rows = torch.arange(R, device="cuda")
    reach = cum[rows, first]
    previous = torch.where(first > 0, cum[rows, (first - 1).clamp(min=0)], torch.zeros_like(first))
    position = torch.arange(D, device="cuda")[None, :]
    keep = (position < first[:, None]) | ((position == first[:, None]) & (reach == n)[:, None])
    multiplicity = torch.zeros(R, index.n_authors, dtype=torch.float32, device="cuda")
    multiplicity.scatter_add_(1, draws, keep.to(torch.float32))
    counts = (multiplicity @ index.group_counts).to(torch.int64)
    used = (multiplicity.to(torch.int64) * index.sizes[None, :]).sum(dim=1)
    over = reach > n
    if bool(over.any()):
        sel = torch.nonzero(over).flatten()
        author = draws[sel, first[sel]]
        need = n - previous[sel]
        slot = torch.arange(index.max_size, device="cuda")[None, :]
        valid = slot < index.sizes[author][:, None]
        keys = torch.where(valid, perm_keys[sel], torch.full_like(perm_keys[sel], float("inf")))
        order = torch.argsort(keys, dim=1, stable=True)
        rank = torch.argsort(order, dim=1)
        chosen = valid & (rank < need[:, None])
        source = (index.starts[author][:, None] + slot).clamp(max=index.n_rows - 1)
        extra = (index.events_sorted[source] & chosen[:, :, None]).sum(dim=1, dtype=torch.int64)
        counts[sel] += extra
        used[sel] += chosen.sum(dim=1)
    return counts, used


def draw_counts(index: ClusterIndex, v: int, n: int, rep_start: int, rep_stop: int, *, tile: int | None = None,
                on_event: Callable[[dict], None] | None = None):
    """Counts int64 [rep_stop - rep_start, K] of the clustered samples of replicates [rep_start, rep_stop)."""
    torch = gpu.require_cuda()
    if not 0 < n < (1 << 24):
        raise ContractError("float32 multiplicity GEMM is exact only for sample sizes below 2^24")
    reps = list(range(rep_start, rep_stop))
    if not reps:
        return torch.zeros(0, N_KEYS, dtype=torch.int64, device="cuda")
    mean_size = index.n_rows / index.n_authors
    draws_guess = math.ceil(n / mean_size * 1.3) + 64
    per_rep = 8 * draws_guess * 6 + 4 * index.n_authors * 3 + index.max_size * (N_KEYS * 2 + 24) + N_KEYS * 16
    guard = gpu.OomGuard("Y02 cluster bootstrap", tile or gpu.plan_tile(per_rep, fraction=0.4, cap=2048),
                         minimum=1, shrink=True, on_event=on_event)
    parts, done = [], 0
    while done < len(reps):
        def run(size):
            chunk = reps[done:done + size]
            draw_base, perm_base = stream_bases(v, n, chunk, "draw"), stream_bases(v, n, chunk, "perm")
            count = draws_guess
            while True:
                draws = author_draws(index, draw_base, count)
                if int(torch.cumsum(index.sizes[draws], dim=1)[:, -1].min()) >= n:
                    break
                count *= 2
            return counts_from_draws(index, draws, n, permutation_keys(index, perm_base))[0], len(chunk)
        counts, taken = guard.run(run)
        parts.append(counts)
        done += taken
    return torch.cat(parts, dim=0)


# ---------------------------------------------------------------------- reference values
def h4_linear_terms(q):
    """Affine form of the model-averaged H4 difference in the observed rates y.

    q[M,2,B,K] (cond 0 = B, 1 = C+).  mean over blocks/keys of (qB-y)^2 - (qC-y)^2 equals
    ``a0[m] - 2 * sum_k beta[m,k] y_k`` with a = qB - qC, s = qB + qC, a0 = mean(a s), beta = mean_b(a)/K.
    """
    torch = gpu.require_cuda()
    qb, qc = q[:, 0], q[:, 1]
    a, s = qb - qc, qb + qc
    m, b, k = a.shape
    return (a * s).sum(dim=(1, 2)) / float(b * k), a.sum(dim=1) / float(b * k)


def h4_delta(q, counts, n: int):
    """Model-averaged H4 difference Delta[m] for observed counts (float64)."""
    a0, beta = h4_linear_terms(q)
    y = _tensor(counts).double() / float(n)
    return a0 - 2.0 * (beta @ y)


def h5_membership(candidate_top, g240_top, n_keys: int = N_KEYS):
    """U[f,k] = 1[k in candidate top-20 of fit f] - 1[k in G240 top-20 of fit f] (float64)."""
    torch = gpu.require_cuda()
    u = torch.zeros(len(candidate_top), n_keys, dtype=torch.float64, device="cuda")
    for f, (c, g) in enumerate(zip(candidate_top, g240_top)):
        u[f, list(c)] += 1.0
        u[f, list(g)] -= 1.0
    return u


def h5_effect(u, counts, n: int):
    """D[f] = sum_k U[f,k] max(c_k - n/1000, 0) / (20 n)  (FPR units); counts int64 [..., K]."""
    torch = gpu.require_cuda()
    excess = torch.clamp(_tensor(counts).double() - n / 1000.0, min=0.0)
    return (excess @ u.T) / float(TOP_K * n)


def plan_calibration(v: int, hist, *, protocol_id: str = PROTOCOL_ID, n_rows: int = N_CALIBRATION) -> dict:
    """Which images of the opposite roster calibrate reference roster ``v`` (no GPU work, no features).

    Returns ``rows`` (indices into roster 3-v in registered order), ``row_ids``, ``folds`` (fold id per row),
    ``authors`` and ``chunk_indices`` (the 512-row original chunks that contain a selected row: re-extract
    those whole chunks, in their original batch grouping, to verify the recorded features digests).
    """
    if v not in (1, 2):
        raise ContractError("reference roster must be 1 or 2")
    cal = hist.rosters[3 - v]
    rows = select_calibration_rows(cal.author_groups, cal.image_ids, protocol_id, MAX_PER_AUTHOR, n_rows)
    authors = [cal.author_groups[i] for i in rows]
    chunk_rows = cal.chunk_rows
    return {"v": v, "calibration_roster": 3 - v, "rows": rows, "row_ids": [cal.row_ids[i] for i in rows],
            "authors": authors, "folds": assign_folds(authors, protocol_id),
            "chunk_indices": sorted({i // chunk_rows for i in rows})}


def fit_historical_calibration(v: int, hist, ratio_provider: Callable, *, protocol_id: str = PROTOCOL_ID,
                               n_rows: int = N_CALIBRATION) -> dict:
    """Reference quantities of reference roster ``v`` (1 -> calibrate on roster 2, 2 -> on roster 1).

    ``ratio_provider(row_ids) -> float64 CUDA [len, 192]`` returns |unit feature . unit key| / tau for the
    given calibration images (extraction happens outside).  Returns tensors for replicate evaluation
    (``a0``, ``beta``, ``u``, ``delta_full``, ``d_full``) and a JSON-able ``report``.
    """
    torch = gpu.require_cuda()
    plan = plan_calibration(v, hist, protocol_id=protocol_id, n_rows=n_rows)
    ref, cal = hist.rosters[v], hist.rosters[3 - v]
    rows, authors, folds, row_ids = plan["rows"], plan["authors"], plan["folds"], plan["row_ids"]
    ratios = _tensor(ratio_provider(row_ids))
    if ratios.shape != (len(rows), N_KEYS):
        raise ContractError("ratio_provider returned an array of the wrong shape")
    index_t = torch.as_tensor(rows, dtype=torch.int64, device="cuda")
    events = cal.events[index_t]
    priors = hist.p0.permute(1, 0, 2).contiguous()                  # [model, fit(=block), key]
    result = calibrate_h4(priors, ratios, events, torch.as_tensor(folds, dtype=torch.int64, device="cuda"),
                          tau=hist.tau)
    holds = calibration_holds(result)
    q = result["q"]
    a0, beta = h4_linear_terms(q)
    counts = ref.events.sum(dim=0, dtype=torch.int64)
    delta_full = a0 - 2.0 * (beta @ (_tensor(counts) / float(ref.n)))
    u = h5_membership(hist.h5_candidate_top20, hist.h5_g240_top20)
    d_full = h5_effect(u, counts, ref.n)
    # per-(model, fit) differences for the report
    y = _tensor(counts) / float(ref.n)
    a, s = q[:, 0] - q[:, 1], q[:, 0] + q[:, 1]
    delta_by_fit = (a * (s - 2.0 * y[None, None, :])).mean(dim=2)
    report = {"reference_roster": v, "calibration_roster": 3 - v, "reference_rows": ref.n,
              "calibration_rows": len(rows), "calibration_authors": len(set(_normalized(a) for a in authors)),
              "calibration_row_ids_sha256": ordered_ids_digest(row_ids),
              "fold_sizes": [int(x) for x in torch.bincount(torch.as_tensor(folds, device="cuda"),
                                                            minlength=N_FOLDS).cpu().tolist()],
              "delta_full": [float(x) for x in delta_full.cpu().tolist()],
              "delta_by_model_fit": [[float(x) for x in row] for row in delta_by_fit.cpu().tolist()],
              "d_full": [float(x) for x in d_full.cpu().tolist()],
              "reference_counts_sha256": array_digest(counts, "<i8"),
              "weights": [[[ [float(x) for x in w] for w in blk] for blk in cond] for cond in
                          result["weights"].permute(1, 0, 2, 3).cpu().tolist()],
              "calibration_holds": holds, "boundary": result["diagnostics"]["boundary"],
              "kkt_ok": bool(all(bool(result["diagnostics"][c]["kkt_ok"].all()) for c in ("B", "C+", "perm")))}
    return {"a0": a0, "beta": beta, "u": u, "delta_full": delta_full, "d_full": d_full, "n": ref.n,
            "calibration": result, "report": report, "folds": folds, "rows": rows}


def reference_arrays(reference: dict) -> dict:
    """Host arrays + JSON report of a reference (checkpoint after the expensive feature extraction)."""
    from .contracts import to_numpy
    return {"arrays": {name: to_numpy(reference[name]) for name in ("a0", "beta", "u", "delta_full", "d_full")},
            "n": reference["n"], "report": reference["report"]}


def reference_from_arrays(arrays: dict, n: int, report: dict) -> dict:
    """Rebuild the tensors needed by :func:`run_precision` from :func:`reference_arrays` output."""
    return {**{name: _tensor(arrays[name]) for name in ("a0", "beta", "u", "delta_full", "d_full")},
            "n": n, "report": report}


# --------------------------------------------------------------------- replicate errors
def replicate_errors(counts, n: int, reference: dict) -> dict:
    """err4 = max_m |Delta_rep - Delta_full| (model-averaged over the two fits), err5 = max_f |D_rep - D_full|."""
    torch = gpu.require_cuda()
    y = _tensor(counts) / float(n)
    delta = reference["a0"][None, :] - 2.0 * (y @ reference["beta"].T)
    d = h5_effect(reference["u"], counts, n)
    d4 = delta - reference["delta_full"][None, :]
    d5 = d - reference["d_full"][None, :]
    return {"err4": d4.abs().amax(dim=1), "err5": d5.abs().amax(dim=1), "d4": d4, "d5": d5}


@dataclass
class RangeResult:
    v: int
    n: int
    rep_start: int
    rep_stop: int
    err4: object
    err5: object
    d4: object
    d5: object
    counts_sha256: str

    def host(self) -> dict:
        return {"v": self.v, "n": self.n, "rep_start": self.rep_start, "rep_stop": self.rep_stop,
                "err4": self.err4.cpu().numpy(), "err5": self.err5.cpu().numpy(), "d4": self.d4.cpu().numpy(),
                "d5": self.d5.cpu().numpy(), "counts_sha256": self.counts_sha256}


def run_range(index: ClusterIndex, reference: dict, v: int, n: int, rep_start: int, rep_stop: int, *,
              tile: int | None = None, on_event=None) -> RangeResult:
    """One resumable range of replicates; its digest covers the raw counts (exact integers)."""
    counts = draw_counts(index, v, n, rep_start, rep_stop, tile=tile, on_event=on_event)
    errors = replicate_errors(counts, n, reference)
    return RangeResult(v, n, rep_start, rep_stop, errors["err4"], errors["err5"], errors["d4"], errors["d5"],
                       array_digest(counts, "<i8"))


def percentile_higher(values, numerator: int = 9, denominator: int = 10):
    """numpy ``method='higher'`` quantile q = numerator/denominator, by integer arithmetic.

    Sorted ascending ``x``; the virtual index is q (R - 1) and 'higher' takes ``x[ceil(q (R - 1))]``, here
    ``ceil(num (R - 1) / den) = (num (R - 1) + den - 1) // den`` evaluated exactly (no float product).
    """
    torch = gpu.require_cuda()
    x = torch.sort(_tensor(values).flatten()).values
    r = x.numel()
    if r == 0:
        raise ContractError("no replicate errors")
    return x[(numerator * (r - 1) + denominator - 1) // denominator]


def summarize_errors(err4, err5) -> dict:
    out = {}
    for name, values in (("err4", err4), ("err5", err5)):
        out[name] = {"p50": float(percentile_higher(values, 1, 2)), "p90_higher": float(percentile_higher(values)),
                     "p95": float(percentile_higher(values, 19, 20)), "p99": float(percentile_higher(values, 99, 100)),
                     "max": float(_tensor(values).max()), "mean": float(_tensor(values).mean())}
    return out


# --------------------------------------------------------------------------- sizing rule
def select_sizes(summaries: dict, candidates: Sequence[int] = H4_N_CANDIDATES,
                 limit4: float = float(H4_PRECISION_LIMIT), limit5: float = float(H5_PRECISION_LIMIT)) -> dict:
    """Sample-size decision from the 90th-percentile errors.

    ``summaries[(v, n)] = {"err4": {"p90_higher": x}, "err5": {"p90_higher": y}}`` for v in (1, 2).  A candidate n
    passes a hypothesis iff BOTH rosters have p90 <= limit (equality passes); monotonicity in n is not
    assumed.  Rules: intersection non-empty -> minimal common n; both sets non-empty but disjoint -> each own
    minimum (the larger physical roster serves both, the smaller view is a registered prefix); one empty ->
    only the other hypothesis runs; both empty -> nothing may be registered (no Y03).
    """
    per, s4, s5 = {}, [], []
    for n in candidates:
        entry = {}
        for hyp, key, limit in (("H4", "err4", limit4), ("H5", "err5", limit5)):
            by_roster = {v: float(summaries[(v, n)][key]["p90_higher"]) for v in (1, 2)}
            failing = {v: value for v, value in by_roster.items() if not value <= limit}
            entry[hyp] = {"pass": not failing, "p90_by_roster": by_roster, "limit": limit,
                          "reason": None if not failing else
                          "; ".join(f"roster {v} p90 {value:.6g} > {limit:.6g}" for v, value in sorted(failing.items()))}
        per[n] = entry
        if entry["H4"]["pass"]:
            s4.append(n)
        if entry["H5"]["pass"]:
            s5.append(n)
    common = sorted(set(s4) & set(s5))
    if common:
        decision, n4, n5 = "COMMON", common[0], common[0]
    elif s4 and s5:
        decision, n4, n5 = "SEPARATE", min(s4), min(s5)
    elif s4:
        decision, n4, n5 = "H4_ONLY", min(s4), None
    elif s5:
        decision, n4, n5 = "H5_ONLY", None, min(s5)
    else:
        decision, n4, n5 = "NONE", None, None
    active = [h for h, n in (("H4", n4), ("H5", n5)) if n is not None]
    hold = {h: None if h in active else "PRECISION_NOT_MET: no candidate n passes both rosters" for h in ("H4", "H5")}
    return {"S4": s4, "S5": s5, "intersection": common, "decision": decision, "n4": n4, "n5": n5,
            "physical_n": max([n for n in (n4, n5) if n is not None], default=None), "active": active,
            "hold": hold, "per_candidate": per,
            "minimum_n": {"H4": min(s4, default=None), "H5": min(s5, default=None)},
            "first_failures": {h: next((per[n][h]["reason"] for n in candidates if not per[n][h]["pass"]), None)
                               for h in ("H4", "H5")},
            "rule": "p90('higher') <= limit on BOTH historical rosters; equality passes; no monotonicity assumed"}


# ------------------------------------------------------------------------- orchestration
class MemoryStore:
    """In-memory range store (the stage runner supplies a disk-backed one with the same two methods)."""

    def __init__(self):
        self.items = {}

    def load(self, v, n, start, stop):
        return self.items.get((v, n, start, stop))

    def save(self, result: RangeResult):
        self.items[(result.v, result.n, result.rep_start, result.rep_stop)] = result


def run_precision(hist, references: dict, *, candidates: Sequence[int] = H4_N_CANDIDATES,
                  reps: int = BOOTSTRAP_REPS, range_size: int = 1000, store=None,
                  progress: Callable | None = None, on_event=None, tile: int | None = None,
                  safe_point: Callable[[], None] | None = None) -> dict:
    """Run (or resume) every (v, n) replicate range and produce the ``Y02/sizing.json`` content.

    ``references[v]`` is the result of :func:`fit_historical_calibration`.  Completed ranges found in ``store``
    are reused (their digests are re-checked by the store owner).  ``safe_point()`` is called between ranges
    (pause/stop requests); ``progress(done, total, note)`` reports finished ranges.
    """
    store = store if store is not None else MemoryStore()
    indexes = {v: build_cluster_index(hist.rosters[v].author_groups, hist.rosters[v].events) for v in (1, 2)}
    ranges = [(v, n, s, min(s + range_size, reps)) for v in (1, 2) for n in candidates
              for s in range(0, reps, range_size)]
    pieces: dict = {}
    for done, (v, n, start, stop) in enumerate(ranges):
        if safe_point:
            safe_point()
        result = store.load(v, n, start, stop)
        reused = result is not None
        if not reused:
            started = time.monotonic()
            result = run_range(indexes[v], references[v], v, n, start, stop, tile=tile, on_event=on_event)
            store.save(result)
        pieces.setdefault((v, n), []).append(result)
        if progress:
            progress(done + 1, len(ranges), f"v={v} n={n} reps {start}-{stop}" + (" (reused)" if reused else ""))
    summaries, digests, per_fit = {}, {}, {}
    torch = gpu.require_cuda()
    for (v, n), parts in pieces.items():
        parts.sort(key=lambda r: r.rep_start)
        err4 = torch.cat([p.err4 for p in parts])
        err5 = torch.cat([p.err5 for p in parts])
        if err4.numel() != reps:
            raise ContractError(f"replicate ranges of (v={v}, n={n}) are incomplete")
        summaries[(v, n)] = summarize_errors(err4, err5)
        d4 = torch.cat([p.d4 for p in parts])
        d5 = torch.cat([p.d5 for p in parts])
        per_fit[(v, n)] = {"model_p90": [float(percentile_higher(d4[:, m].abs())) for m in range(d4.shape[1])],
                           "fit_p90": [float(percentile_higher(d5[:, f].abs())) for f in range(d5.shape[1])]}
        digests[(v, n)] = sha256_bytes("".join(p.counts_sha256 for p in parts).encode())
    decision = select_sizes(summaries, candidates)
    return {"protocol_id": PROTOCOL_ID, "seed_base": SEED_BASE, "reps": reps, "candidates": list(candidates),
            "rng": "CounterRng(741205, v, n, rep, stream) splitmix64 counter streams 'draw'/'perm' on the GPU "
                   "(deviation from NumPy PCG64 SeedSequence: GPU-only rule)",
            "percentile": "numpy method='higher', index ceil(0.9 (R-1)) by integer arithmetic",
            "tolerance": {"H4_FPR2": float(H4_PRECISION_LIMIT), "H5_FPR": float(H5_PRECISION_LIMIT)},
            "reference": {str(v): references[v]["report"] for v in (1, 2)},
            "summary": {f"v{v}_n{n}": s for (v, n), s in sorted(summaries.items())},
            "per_component_p90": {f"v{v}_n{n}": s for (v, n), s in sorted(per_fit.items())},
            "replicate_counts_sha256": {f"v{v}_n{n}": s for (v, n), s in sorted(digests.items())},
            "decision": decision}
