"""I regenerate the H4 component intervals and verify the archived contrast endpoints."""
import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT / "q17")]
from q17 import emit, plan, require, file_hash
from sensitivity import refit
from evaluate import contrasts
import refit_h4 as h4
import numpy as np


def verify(source: str, tile: int) -> None:
    cfg = plan()
    protocol, rows, signatures = h4.read_inputs()
    results = ROOT / "q17/results"
    origin = ROOT / ("stored" if source == "stored" else "raw/replay")
    rebuilt = ROOT / ("refit_" + source + ("" if tile == 32 else f"_tile{tile}"))
    report = h4.json.loads((rebuilt / "rebuild.json").read_text(encoding="utf8"))
    require(report["source"] == origin.relative_to(ROOT).as_posix() and
            report["output_sha256"] == file_hash(rebuilt / "predictions.npy") and
            report["registered"]["p0"]["max_abs"] <= 4e-12,
            "I require a verified refit of the complete panel")
    q = np.load(rebuilt / "predictions.npy", allow_pickle=False)
    pred = ROOT / "reference/predictions.npz"
    require(file_hash(pred) == "b83250285fd5d4d0d6e5902807b60eae458a27c16327b1d96f7f5fd7e6ab8e31",
            "Unexpected forecast reference")
    with np.load(pred, allow_pickle=False) as data:
        priors = data["p0"]
    author_ids = np.unique([r["author_group"] for r in rows["C"]], return_inverse=True)[1]
    events = np.unpackbits(h4.read_chunks(origin, rows, signatures, "C", "bits"),
                           axis=1, bitorder="little").astype(bool)
    u = dict(authors=author_ids, folds=np.array([int(r["fold_id"]) for r in rows["C"]]),
             z=h4.read_chunks(origin, rows, signatures, "C", "continuous"), events=events,
             priors=priors, tau=protocol["detector_policy"]["tau"], dimension=cfg["dimension"])
    require(np.array_equal(events, u["z"] > 1) and len(np.unique(author_ids)) == cfg["authors"],
            "Check calibration rows")
    base, gap = refit(u, cfg)
    np.testing.assert_allclose(q, base, atol=4e-12, rtol=0)
    emit(2, "Reconstructed forecasts on CPU")
    boot = []
    for i in range(cfg["refits"]):
        fitted, residual = refit(u, cfg, index=i)
        gap = max(gap, residual)
        boot.append(fitted)
        if (i+1) % 10 == 0:
            emit(2 + 83*(i+1)/cfg["refits"], f"Calibration author refits {i+1}/{cfg['refits']}")
    pairs = [tuple(cfg["rules"].index(rule) for rule in term.split("-")) for term in cfg["differences"]]
    with (results / "contrasts.csv").open(encoding="utf-8-sig", newline="") as stream:
        lookup = {(r["view"], r["model"], r["contrast"]): r for r in csv.DictReader(stream)}
    require(len(lookup) == 52, "Missing comparison")
    deviations = {}
    for n, view in enumerate(("V1", "V2")):
        # Y09 encoded evaluation clusters in order of first appearance.
        # C instead uses the lexical order preserved by the author pseudonyms.
        groups = {}
        ids = np.array([groups.setdefault(r["author_group"], len(groups)) for r in rows[view]])
        require(len(groups) == 3564, "Different evaluation groups")
        y = np.unpackbits(h4.read_chunks(origin, rows, signatures, view, "bits"), axis=1, bitorder="little")
        entries, fixed, cal = contrasts(cfg, view, q, y, ids, np.array(boot), pairs)
        for name, array in [("evaluation", fixed), ("calibration", cal)]:
            recorded = np.load(results / f"{view}_{name}.npy", allow_pickle=False)
            np.testing.assert_allclose(array, recorded, rtol=0, atol=1e-18)
            deviations[f"{view}_{name}"] = float(np.max(np.abs(array-recorded)))
        for row in entries:
            original = lookup.pop((view, row["model"], row["contrast"]))
            for key in row.keys() - {"view","model","contrast"}:
                np.testing.assert_allclose(float(original[key]), row[key], atol=1e-18, rtol=0)
        emit(92 + 7*n, f"{view} paired draws and 26 contrasts verified")
    require(not lookup, "Missing contrasts")
    h4.save(rebuilt / "component_check.json", dict(
        source=source, forecast_max_abs=float(np.max(np.abs(q-base))), 
        max_simplex_gap=float(gap), paired_loss_max_abs=deviations, calibration_refits=len(boot),
        evaluation_draws_per_view=cfg["author_resamples"], contrasts=52, zip_required=False,
        source_files={p.name:file_hash(p) for p in [Path(__file__), ROOT / "refit_h4.py",
                    *sorted((ROOT / "q17").glob("*.py"))]}, status="PASS"))
    emit(100, "PASS. Matched all 52 contrasts, paired draws and sensitivity bounds without archives")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=("stored", "raw"), default="stored")
    parser.add_argument("--tile", type=int, default=32, choices=(1,2,4,8,16,32))
    args = parser.parse_args()
    verify(args.source, args.tile)
