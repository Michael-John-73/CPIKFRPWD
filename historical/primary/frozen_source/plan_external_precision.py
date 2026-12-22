"""Size a finite-roster follow-up using completed COCO events only."""
import argparse
import hashlib
import json
import os
import platform
import sys
from datetime import datetime, timedelta
from pathlib import Path
from time import monotonic

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import scipy
from scipy.sparse import csr_matrix
from scipy.stats import binom

ROOT = Path(__file__).resolve().parents[1]
DONOR_DIR = ROOT / "runs/research_fixed_roster_v1_reference"
EVENTS = DONOR_DIR / "reference_events.npz"
LOCK = DONOR_DIR / "analysis_lock.json"
PIN = ROOT / "reports/P39_repair/fixed_study/rank8_release_v2/forecast_pin.json"
CONFIG = ROOT / "configs/research_fixed_roster_v1.json"
DEST = ROOT / "reports/external_design_v1/planning.json"
GRID = (5_000, 10_000, 20_000, 30_000, 40_000, 50_000)
REPEATS, SEED, KEYS, K = 3_000, 20261203, 192, 20
ALPHA = .001
TOLERANCE = {"H1_FPR2": 1e-8, "H3_FPR": 5e-5}
CHECKS = len(GRID) * 2 * 2 * len(TOLERANCE)
UPPER_RANK = int(binom.ppf(1 - .01 / CHECKS, REPEATS, .95)) + 1


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(report):
    DEST.parent.mkdir(parents=True, exist_ok=True)
    temporary = DEST.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2,
                                    allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(DEST)


def progress(start, done, total, task):
    elapsed = monotonic() - start
    estimate = str(timedelta(seconds=round(elapsed * (total - done) / done))) if done else "estimating"
    bar = "#" * done + "-" * (total - done)
    print(f"{datetime.now().astimezone().isoformat(timespec='seconds')} [{bar}] {done}/{total} percent={100*done/total:.0f} "
          f"elapsed={timedelta(seconds=round(elapsed))} ETA={estimate} {task}", flush=True)


def scaled_numerators(counts, row_count, anchor_weights, top_weights):
    # Both endpoints have a fixed scale times row_count as denominator.
    # Keep the positive part and their changes exact at discrete boundaries.
    covariance = counts @ anchor_weights
    excess = np.maximum(1000 * counts - row_count, 0)
    return np.column_stack((covariance, excess @ top_weights))


def donor_classes(events):
    packed, freq = np.unique(np.packbits(events, axis=1), axis=0, return_counts=True)
    patterns = csr_matrix(np.unpackbits(packed, axis=1).T, dtype=np.int64)
    if not np.array_equal(patterns @ freq, events.sum(axis=0)):
        raise ValueError("Grouped image vectors failed exact per-key count replay")
    return patterns, freq


def simulate(patterns, freq, sample_size, cluster, rng, anchor_weights, top_weights, scale, target):
    # For the pair stress, drawing m rows and repeating each twice yields the same
    # 192 proportions as m independent rows. All keys share every draw.
    draws_per_sample = sample_size // cluster
    errors = np.empty((REPEATS, 2))
    for offset in range(0, REPEATS, 100):
        size = min(100, REPEATS - offset)
        draws = rng.multinomial(draws_per_sample, freq / freq.sum(), size=size)
        counts = (patterns @ draws.T).T
        values = scaled_numerators(counts, draws_per_sample, anchor_weights, top_weights)
        absolute_numerator = np.abs(values * freq.sum() - target * draws_per_sample)
        errors[offset:offset + size] = absolute_numerator / (scale * freq.sum() * draws_per_sample)
    return dict(zip(TOLERANCE, (
        {"q95_higher": float(np.quantile(column, .95, method="higher")),
         "q95_mc_upper": float(np.partition(column, UPPER_RANK - 1)[UPPER_RANK - 1])}
        for column in errors.T
    )))


def main(restart):
    start = monotonic()
    total = len(GRID) * 4
    progress(start, 0, total, "Checking sealed COCO A/B inputs")
    sources = {p.relative_to(ROOT).as_posix(): sha(p) for p in (EVENTS, PIN, CONFIG, LOCK, Path(__file__).resolve())}
    lock = read(LOCK)
    if (sha(LOCK) != LOCK.with_suffix(".sha256").read_text().strip()
        or sha(PIN) != lock["forecast_pin_sha256"]
        or sources[EVENTS.relative_to(ROOT).as_posix()] != lock["files_sha256"][EVENTS.relative_to(ROOT).as_posix()]):
        raise ValueError("COCO original-analysis hash mismatch")
    design = read(CONFIG)
    if (design["primary_uniform_keys"], design["primary_nominal_FPR"],
        design["nominal_tails"][design["primary_tail_index"]]) != (KEYS, ALPHA, ALPHA):
        raise ValueError("COCO key or nominal tail contract mismatch")
    orders = read(PIN)["audit_orders"]
    for model in ("M", "G"):
        if len(orders[model]) != 2 or any(sorted(row) != list(range(KEYS)) for row in orders[model]):
            raise ValueError(f"{model}: corrupt sealed order")
    top_weights = np.zeros(KEYS, dtype=np.int64)
    for r in range(2):
        top_weights[orders["M"][r][:K]] += 1
        top_weights[orders["G"][r][:K]] -= 1
    with np.load(EVENTS, allow_pickle=False) as data:
        donors = {}
        for donor in ("a", "b"):
            raw = data[donor]
            if raw.shape != (50_000, 201, 3) or raw.dtype != np.bool_ or not data[donor+"_request_valid"].all():
                raise ValueError(f"Invalid COCO {donor} events")
            donors[donor] = raw[:, :KEYS, design["primary_tail_index"]].copy()
    anchor_counts = donors["a"].sum(axis=0) + donors["b"].sum(axis=0)
    anchor_weights = KEYS * anchor_counts - anchor_counts.sum()
    anchor_rows = len(donors["a"]) + len(donors["b"])
    scale = np.array([anchor_rows * KEYS**2, 2 * K * 1000], dtype=np.float64)
    software = {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__}
    report = {
        "schema": "paper9-external-design-precision-v1", "status": "PLANNING_IN_PROGRESS",
        "input_sha256": sources, "software": software, "math_threads": 1, "n_grid": GRID,
        "replicates_per_scenario": REPEATS, "base_seed": SEED, "seed_rule": "SeedSequence([base, donor_index_0_A_1_B, cluster_size, candidate_N]); PCG64",
        "uniform_keys": KEYS, "nominal_FPR": ALPHA, "K": K, "tolerances": TOLERANCE,
        "events": "Original sealed Boolean events on COCO A/B only. Each complete 192-key image row sampled jointly with replacement from donor-specific event-vector classes.",
        "H1_FPR2": "Centered cross-covariance, denominator 192, against fixed equally weighted COCO A/B anchor. Anchor is never resampled.",
        "H3_FPR": "Mean over two sealed fits of (M minus raw G) mean positive excess over nominal FPR in each top 20.",
        "target": "For each donor, center both deviations on the endpoints from all 50,000 actual donor rows.",
        "stress": "Cluster size 1 = iid empirical rows; size 2 = independent empirical draws, each copied twice. Four cases are design scenarios, not external-domain observations.",
        "scope": "Conditional stability on two historical empirical distributions. The anchor includes both donors. No external scoring, generalization guarantee, power estimate or inferential confidence interval.",
        "mc_bound": {"quantile": .95, "observed_quantile_method": "higher", "simultaneous_confidence_at_least": .99,
                     "comparisons": CHECKS, "one_sided_alpha_per_comparison": .01 / CHECKS,
                     "upper_order_statistic_1based": UPPER_RANK,
                     "definition": "1+BinomPPF(1-.01/48; 3000,.95); simultaneous coverage for bootstrap quantiles by Bonferroni over all candidate/endpoint/scenario combinations."},
        "selection": "Smallest prespecified N whose MC upper q95 is <= each endpoint tolerance in each of four scenarios; no extrapolation.",
        "donors": {}, "scenarios": [], "grid_summary": [], "selected_N_per_external_roster": None
    }
    if DEST.exists() and not restart:
        prior = read(DEST)
        if prior["input_sha256"] != sources or prior["software"] != software:
            raise ValueError("Checkpoint source/software changed. Review the difference and use --restart to recompute from zero.")
        report["scenarios"] = prior["scenarios"]
    finished = {(s["donor"], s["cluster_size"], s["N"]) for s in report["scenarios"]}
    if len(finished) != len(report["scenarios"]):
        raise ValueError("Duplicate scenarios in precision checkpoint")
    for d, (donor, events) in enumerate(donors.items()):
        patterns, freq = donor_classes(events)
        target = scaled_numerators(events.sum(axis=0), len(events), anchor_weights, top_weights)[0]
        donor_endpoints = target / (scale * len(events))
        report["donors"][donor] = {"rows": len(events), "unique_event_vectors": len(freq),
                                   "detections": int(events.sum()), "full_endpoints": dict(zip(TOLERANCE, donor_endpoints.tolist()))}
        for cluster in (1, 2):
            for n in GRID:
                if (donor, cluster, n) in finished:
                    continue
                rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([SEED, d, cluster, n])))
                result = simulate(patterns, freq, n, cluster, rng, anchor_weights, top_weights, scale, target)
                report["scenarios"].append({"donor": donor, "N": n, "cluster_size": cluster, **result})
                save(report)
                progress(start, len(report["scenarios"]), total, f"donor={donor} N={n} cluster={cluster}")
    for n in GRID:
        scenarios = [s for s in report["scenarios"] if s["N"] == n]
        if len(scenarios) != 4:
            raise ValueError(f"Incomplete planned grid at N={n}")
        worst = {key: max(s[key]["q95_mc_upper"] for s in scenarios) for key in TOLERANCE}
        passed = all(worst[k] <= tol for k, tol in TOLERANCE.items())
        report["grid_summary"].append({"N": n, "worst_mc_upper": worst, "passed": passed})
        if passed and report["selected_N_per_external_roster"] is None:
            report["selected_N_per_external_roster"] = n
    report["status"] = ("DESIGN_PRECISION_TARGET_MET" if report["selected_N_per_external_roster"]
                        else "NO_CANDIDATE_MEETS_BOTH_TARGETS_WITHIN_GRID")
    save(report)
    progress(start, total, total, f"{report['status']} selected_N={report['selected_N_per_external_roster']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--restart", action="store_true", help="Recompute all design scenarios")
    try:
        main(parser.parse_args().restart)
    except KeyboardInterrupt:
        sys.exit("Paused. Rerun the same command to resume after the last complete scenario.")
    except (OSError, ValueError, KeyError) as error:
        sys.exit(f"Planning stopped: {error}. Please restore the named historical input or writable E: output and rerun.")
