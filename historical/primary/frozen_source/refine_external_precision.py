"""Execute the single registered high-precision Monte Carlo calculation on COCO."""
import hashlib
import json
import os
import platform
import sys
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from time import monotonic

import plan_external_precision as original
import numpy as np
import scipy
from scipy.stats import binom

ROOT = original.ROOT
PILOT = original.DEST
PLAN = PILOT.with_name("refinement_lock.json")
OUTPUT = PILOT.with_name("planning_refined.json")
PLAN_SHA = "53a47eefaaaf7bcb7be0a62d3a145ecad3ba9f30b2fc929fefc5e04330f20baf"
KST = timezone(timedelta(hours=9))


@contextmanager
def exclusive_writer():
    import msvcrt

    # Windows enforces this nonblocking range lock across sessions on the same
    # filesystem. Its offset is beyond EOF; the read-only plan remains readable.
    with PLAN.open("rb") as stream:
        stream.seek(1 << 20)
        try:
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as error:
            raise ValueError("Another refinement writer is active or the plan cannot be locked") from error
        try:
            yield
        finally:
            stream.seek(1 << 20)
            msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)


def digest(payload):
    data = {k: v for k, v in payload.items() if k != "checkpoint_sha256"}
    serial = json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(serial.encode()).hexdigest()


def save(report):
    report["checkpoint_sha256"] = digest(report)
    temp = OUTPUT.with_suffix(".json.tmp")
    temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(OUTPUT)


def progress(start, completed, total, baseline, description):
    elapsed = monotonic() - start
    rate = completed - baseline
    eta = (str(timedelta(seconds=round(elapsed * (total - completed) / rate))) if rate > 0
           else "0:00:00" if completed == total else "estimating")
    bar = "#" * completed + "-" * (total - completed)
    print(f"{datetime.now(KST).isoformat(timespec='seconds')} [{bar}] {completed}/{total} "
          f"percent={100*completed/total:.0f} elapsed={timedelta(seconds=round(elapsed))} ETA={eta} {description}", flush=True)


def simulate(patterns, freq, draws_per_sample, rng, anchor_weights, top_weights, target, scale, repetitions, upper_rank):
    errors = np.empty((repetitions, 2))
    probabilities = freq / freq.sum()
    for offset in range(0, repetitions, 100):
        size = min(repetitions - offset, 100)
        draws = rng.multinomial(draws_per_sample, probabilities, size=size)
        counts = (patterns @ draws.T).T
        values = original.scaled_numerators(counts, draws_per_sample, anchor_weights, top_weights)
        error_numerator = np.abs(values * freq.sum() - target * draws_per_sample)
        errors[offset:offset + size] = error_numerator / (scale * freq.sum() * draws_per_sample)
    ordered = np.sort(errors, axis=0)
    return {key: {"q95_higher": float(np.quantile(col, .95, method="higher")),
                  "q95_mc_upper": float(col[upper_rank - 1])}
            for key, col in zip(original.TOLERANCE, ordered.T)}


def run():
    start = monotonic()
    if original.sha(PLAN) != PLAN_SHA:
        raise ValueError("Registered refinement plan changed")
    plan, pilot = original.read(PLAN), original.read(PILOT)
    if original.sha(PILOT) != plan["initial_report_sha256"]:
        raise ValueError("Original pilot fingerprint changed")
    for name, expected in pilot["input_sha256"].items():
        if original.sha(ROOT / name) != expected:
            raise ValueError(f"Historical input fingerprint changed: {name}")
    grid, tolerances = plan["n_grid"], plan["tolerances"]
    if grid != pilot["n_grid"] or tolerances != original.TOLERANCE:
        raise ValueError("Refinement grid or tolerance differs from the registered pilot")
    tasks = [(d, c, n) for d in ("a", "b") for c in (1, 2) for n in grid]
    total = len(tasks)
    reps = plan["replicates_per_scenario"]
    bounds = total * len(tolerances)
    upper_rank = int(binom.ppf(1 - .01 / bounds, reps, .95)) + 1
    provenance = {**pilot["input_sha256"], **{
        p.relative_to(ROOT).as_posix(): original.sha(p)
        for p in (PLAN, PILOT, Path(__file__).resolve())}}
    software = {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                "platform": platform.platform(), "math_threads": 1, "workers": 1,
                "rng": "NumPy PCG64, SeedSequence([locked seed, 0=A/1=B, cluster size, N]); deterministic per scenario"}
    report = {"schema": "paper9-final-precision-refinement-v1", "status": "IN_PROGRESS",
              "inputs_sha256": provenance, "software": software, "refinement_lock_sha256": PLAN_SHA,
              "base_seed": plan["base_seed"], "replicates_per_scenario": reps, "n_grid": grid,
              "tolerances": tolerances, "units": {"H1": "FPR squared", "H3": "FPR"},
              "anchor": pilot["H1_FPR2"], "H3": pilot["H3_FPR"], "stress": pilot["stress"],
              "target": pilot["target"], "uniform_keys": 192, "K": 20, "nominal_FPR": .001, "scope": plan["scope"],
              "mc_bound": {"quantile": .95, "reported_empirical_quantile": "higher", "family_coverage_at_least": .99,
                           "comparisons": bounds, "one_sided_alpha_per_comparison": .01 / bounds,
                           "upper_order_statistic_1based": upper_rank,
                           "definition": f"1+binom.ppf(1-.01/{bounds},{reps},.95)"},
              "selection": pilot["selection"], "donors": {}, "scenarios": [], "grid_summary": [],
              "selected_N_per_external_roster": None}
    if OUTPUT.exists():
        stored = original.read(OUTPUT)
        if (stored["checkpoint_sha256"] != digest(stored) or stored["inputs_sha256"] != provenance
            or stored["software"] != software):
            raise ValueError("Checkpoint fingerprint, inputs or software changed; review before continuing")
        report = stored
    baseline = len(report["scenarios"])
    saved_tasks = [(s["donor"], s["cluster_size"], s["N"]) for s in report["scenarios"]]
    if saved_tasks != tasks[:baseline]:
        raise ValueError("Checkpoint scenario order does not match the lock")
    progress(start, baseline, total, baseline, "Verified lock and checkpoint")
    if report["status"] != "IN_PROGRESS":
        if len(saved_tasks) != total:
            raise ValueError("Final record has missing scenarios")
        print(f"Registered final result already available: {report['status']} N={report['selected_N_per_external_roster']}", flush=True)
        return
    orders = original.read(original.PIN)["audit_orders"]
    top_weights = np.zeros(original.KEYS, dtype=np.int64)
    for r in range(2):
        top_weights[orders["M"][r][:original.K]] += 1
        top_weights[orders["G"][r][:original.K]] -= 1
    with np.load(original.EVENTS, allow_pickle=False) as data:
        tail = original.read(original.CONFIG)["primary_tail_index"]
        donors = {d: data[d][:, :original.KEYS, tail].copy() for d in ("a", "b")}
    anchor_counts = sum(rows.sum(axis=0) for rows in donors.values())
    anchor_weights = original.KEYS * anchor_counts - anchor_counts.sum()
    scale = np.array([sum(map(len, donors.values())) * original.KEYS**2, 2 * original.K * 1000], dtype=np.float64)
    for d, (donor, events) in enumerate(donors.items()):
        patterns, freq = original.donor_classes(events)
        target = original.scaled_numerators(events.sum(axis=0), len(events), anchor_weights, top_weights)[0]
        endpoints = dict(zip(tolerances, (target / (scale * len(events))).tolist()))
        if endpoints != pilot["donors"][donor]["full_endpoints"]:
            raise ValueError(f"Historical endpoint replay failed for {donor}")
        report["donors"][donor] = pilot["donors"][donor]
        for active_donor, cluster, n in tasks[baseline:]:
            if active_donor != donor:
                continue
            rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([plan["base_seed"], d, cluster, n])))
            result = simulate(patterns, freq, n // cluster, rng, anchor_weights, top_weights, target, scale, reps, upper_rank)
            report["scenarios"].append({"donor": donor, "cluster_size": cluster, "N": n, **result})
            save(report)
            progress(start, len(report["scenarios"]), total, baseline, f"donor={donor} N={n} cluster={cluster}")
    for n in grid:
        rows = [s for s in report["scenarios"] if s["N"] == n]
        if len(rows) != 4:
            raise ValueError(f"Missing scenario at N={n}")
        worst = {k: max(s[k]["q95_mc_upper"] for s in rows) for k in tolerances}
        passed = all(worst[k] <= t for k, t in tolerances.items())
        report["grid_summary"].append({"N": n, "worst_mc_upper": worst, "passed": passed})
        if passed and report["selected_N_per_external_roster"] is None:
            report["selected_N_per_external_roster"] = n
    report["status"] = ("DESIGN_PRECISION_TARGET_MET" if report["selected_N_per_external_roster"]
                        else "NO_CANDIDATE_MEETS_BOTH_TARGETS_WITHIN_GRID")
    save(report)
    progress(start, total, total, baseline, f"{report['status']} N={report['selected_N_per_external_roster']}")


if __name__ == "__main__":
    if os.name != "nt":
        sys.exit("This project runner requires local Windows for its exclusive checkpoint guard.")
    try:
        with exclusive_writer():
            run()
    except KeyboardInterrupt:
        sys.exit("Paused. Run the same command to resume the single registered calculation.")
    except (KeyError, ValueError, OSError) as error:
        sys.exit(f"Refinement stopped: {error}. Please check the registered inputs, existing writer, or local output directory and resume.")
