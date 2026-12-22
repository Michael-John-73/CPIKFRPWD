"""I regenerate the main manuscript tables and plot series from the shipped H4 inputs."""

import argparse
import csv
import math
from pathlib import Path
from statistics import fmean

import Supplementary_Code_1 as study

ROOT = Path(__file__).resolve().parent
MODELS = ("Bingham", "ACG")
VIEWS = ("V1", "V2")
CELLS = [(model, view) for model in MODELS for view in VIEWS]
CONTRASTS = (
    ("Binary reference", "B", "T1"), ("Binary reference", "B", "S1"),
    ("Binary reference", "B", "T0"), ("Binary reference", "B", "S0"),
    ("Tail estimate", "S1", "T1"), ("Tail estimate", "S0", "T0"),
    ("Regularization", "T0", "T1"), ("Regularization", "Tiso", "T1"),
    ("Regularization", "S0", "S1"), ("Regularization", "M0", "M1"),
    ("Other controls", "M1", "T1"), ("Other controls", "M0", "T0"),
    ("Other controls", "Tshift", "T1"),
)


def load_interval_summary(file, fields):
    """I index the recorded intervals by all keys used in the corresponding exhibit."""
    with (ROOT / "inputs" / file).open(encoding="utf-8", newline="") as handle:
        return {tuple(row[name] for name in fields): row for row in csv.DictReader(handle)}


def mse_for_keys(q, rates, keys, fits):
    return [fmean((row[key] - rates[key])**2 for row in (q[fit] for fit in fits)) for key in keys]


def get_tables_and_series():
    """I calculate values at full precision and round only the display tables."""
    counts, q, _ = study.read_inputs()
    rankings = {
        rule: {fit: sorted(range(study.K), key=lambda key: (-q[rule][fit][key], key)) for fit in study.FITS}
        for rule in ("B", "T1", "S1", "S0", "T0")
    }
    _, _, budgets = study.audit(q, counts)
    intervals = load_interval_summary("table_2_intervals.csv", ("model", "view", "contrast"))
    gain_intervals = load_interval_summary("figure_2_intervals.csv", ("model", "view"))
    values = {(model, view): study.losses(q, counts[view], model) for model, view in CELLS}

    t1, t2, t3a, t3b, t3c, t4, t5, fig2, fig3 = ([] for _ in range(9))
    for model, view in CELLS:
        v = values[model, view]
        loss = v["mse"]
        fits = [fit for fit in study.FITS if fit[0] == model]
        rates = [count / study.N for count in counts[view]]
        loss_b = mse_for_keys(q["B"], rates, range(study.K), fits)
        loss_t = mse_for_keys(q["T1"], rates, range(study.K), fits)
        improved = sum(b > t for b, t in zip(loss_b, loss_t))
        t1.append((model, view, *(f"{loss[key]*1e8:.4f}" for key in ("B0", "B", "T1", "Tshift")),
                   f"{v['gain']*1e8:.4f}", f"{v['gain_percent_vs_B']['T1']:.2f}", f"{improved}/192"))

        reference_set = set(rankings["B"][fits[0]][:20])
        if any(set(rankings[rule][fit][:20]) != reference_set
               for fit in fits for rule in ("B", "T1")):
            raise ValueError("I found a different top-20 set")
        selected_b = fmean(loss_b[key] for key in reference_set)
        selected_t = fmean(loss_t[key] for key in reference_set)
        t3a.append((model, view, f"{selected_b*1e8:.3f}", f"{selected_t*1e8:.3f}",
                    f"{100*(selected_b-selected_t)/selected_b:.2f}",
                    f"{math.sqrt(selected_b)*10000:.2f}", f"{math.sqrt(selected_t)*10000:.2f}",
                    f"{100*20*(selected_b-selected_t)/study.K/v['gain']:.2f}"))
        eligible = [key for key, rate in enumerate(rates) if rate > 0.001]
        misses = {rule: [sum(q[rule][fit][key] < 0.001 for fit in fits) for key in eligible]
                  for rule in ("B", "T1")}
        t3b.append((model, view, len(eligible)*len(fits), *(sum(misses[rule]) for rule in ("B", "T1")),
                    *(f"{sum(count > 0 for count in misses[rule])}/{len(eligible)}" for rule in ("B", "T1"))))

        mean_b, mean_t = (fmean(fmean(q[rule][fit][key] - rates[key] for key in range(study.K))**2
                                for fit in fits) for rule in ("B", "T1"))
        mean_gain = mean_b-mean_t
        limits = gain_intervals[model, view]
        fig2.append((model, view, v["gain"], loss["B"]-loss["Tshift"],
                     float(limits["bootstrap_p025"]), float(limits["bootstrap_p975"]),
                     v["gain"]-mean_gain, mean_gain))

    for family, lhs, rhs in CONTRASTS:
        delta, e, c = [], 0, 0
        name = f"{lhs}-{rhs}"
        for model, view in CELLS:
            loss = values[model, view]["mse"]
            diff = loss[lhs]-loss[rhs]
            row = intervals[model, view, name]
            delta.append(f"{diff*1e8:.4f}")
            for prefix in ("eval", "cal"):
                lo, hi = float(row[f"{prefix}_p025"]), float(row[f"{prefix}_p975"])
                excludes = (diff > 0 and lo > 0) or (diff < 0 and hi < 0)
                e += int(excludes and prefix == "eval")
                c += int(excludes and prefix == "cal")
        t2.append((family, name, *delta, e, c))

    fits = [fit for fit in study.FITS if fit[0] == "Bingham"]
    for view, key in (("V1", 168), ("V2", 9), ("V2", 21), ("V1", 152), ("V2", 152)):
        count = counts[view][key]
        rate = count/study.N
        misses = [sum(q[rule][fit][key] < 0.001 for fit in fits) for rule in ("B", "T1")]
        errors = [f"{math.sqrt(fmean((q[rule][fit][key]-rate)**2 for fit in fits))*10000:.3f}"
                  for rule in ("B", "T1")]
        t3c.append((view, key, count, *misses, *errors))

    for rule, by_fit in rankings.items():
        same, reorder, changes = 0, 0, []
        for fit in study.FITS:
            first, second = rankings["B"][fit][:20], by_fit[fit][:20]
            shared = set(first) & set(second)
            same += len(shared) == 20
            reorder += [key for key in first if key in shared] != [key for key in second if key in shared]
            changes.append(sum(a != b for a, b in zip(first, second)))
        ids = by_fit[study.FITS[0]][:20]
        gains = [cell["gain_percent_vs_B"][rule] for cell in values.values()]
        fields = (f"{min(gains):.2f}–{max(gains):.2f}", same, reorder, f"{min(changes)}–{max(changes)}")
        t4.append((rule, *(fields if rule != "B" else ("—",)*4),
                   *(sum(max(0, counts[view][key]-30) for key in ids) for view in VIEWS)))

    for k in (5, 10, 20, 25, 30):
        same = sum(set(rankings["B"][fit][:k]) == set(rankings["T1"][fit][:k]) for fit in study.FITS)
        p = budgets[k]
        t5.append((k, f"{same}/64", *(("0.00" if p[view]["mean_event_difference"] == 0 else f"{p[view]['mean_event_difference']:+.2f}") for view in VIEWS),
                   *(f"{p[view][key]:.2f}" for view in VIEWS for key in ("rmse_B_on_B", "rmse_T1_on_B"))))

    for k in range(1, study.K):
        for view in VIEWS:
            p = budgets.get(k, {}).get(view)
            point = (p["mean_event_difference"], p["rmse_T1_on_B"]-p["rmse_B_on_B"]) if p else ("", "")
            fig3.append((k, view, int(p is None), *point))

    tables = (
        ("table_1", "Table 1. Prediction error on the two evaluation sets",
         ("Model", "Set", "B0 MSE", "B MSE", "T1 MSE", "Shifted MSE", "Gain", "Reduction (%)", "Keys improved"), t1),
        ("table_2", "Table 2. Paired contrasts for scale, pooling and the photographer penalty",
         ("Comparison", "Contrast", "Bingham V1", "Bingham V2", "ACG V1", "ACG V2", "E", "C"), t2),
        ("table_3a", "Table 3A. Prediction error within the top-20 set",
         ("Model", "Set", "B MSE", "T1 MSE", "Reduction (%)", "B RMSE", "T1 RMSE", "Gain share (%)"), t3a),
        ("table_3b", "Table 3B. Missed exceedances across all eligible keys",
         ("Model", "Set", "Eligible pairs", "B missed pairs", "T1 missed pairs", "B keys missed", "T1 keys missed"), t3b),
        ("table_3c", "Table 3C. Misses and prediction errors for selected Bingham keys",
         ("Set", "Key index", "Events per 30,000", "B misses", "T1 misses", "B RMSE", "T1 RMSE"), t3c),
        ("table_4", "Table 4. Top-20 inspection with and without the photographer penalty",
         ("Rule", "MSE gain (%)", "Same set", "Reordered", "Changed positions", "V1 excess", "V2 excess"), t4),
        ("table_5", "Table 5. Detections found and count forecast error by inspection budget",
         ("Keys", "Same set", "V1 count difference", "V2 count difference", "V1 B RMSE", "V1 T1 RMSE", "V2 B RMSE", "V2 T1 RMSE"), t5),
    )
    figures = (
        ("figure_2_data", ("model", "view", "gain", "shift_gain", "bootstrap_p025", "bootstrap_p975", "centered_gain", "level_gain"), fig2),
        ("figure_3_data", ("budget", "view", "boundary_tie", "mean_event_difference", "common_list_rmse_difference"), fig3),
    )
    return tables, figures


def markdown(tables):
    lines = []
    for _, title, columns, rows in tables:
        lines.extend((f"### {title}", "", "| " + " | ".join(columns) + " |",
                      "| " + " | ".join("---" for _ in columns) + " |"))
        lines.extend("| " + " | ".join(str(value) for value in row) + " |" for row in rows)
        lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="Directory for replayed CSV and Markdown files.")
    out = parser.parse_args().output
    out.mkdir(parents=True, exist_ok=True)
    tables, figures = get_tables_and_series()
    for name, columns, rows in [(n, c, r) for n, _, c, r in tables] + list(figures):
        with (out / f"{name}.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(columns)
            writer.writerows(rows)
    (out / "manuscript_tables.md").write_text(markdown(tables), encoding="utf-8", newline="\n")
    print("I regenerated seven table panels and two figure series.")


if __name__ == "__main__":
    main()
