"""I render Figures 2 and 3 from the regenerated manuscript CSV files."""

import argparse
import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt

COLORS = ("#087b75", "#ab4922")


def figure_two(rows, output):
    """I plot the four H4 gains and decompose them into mean and key-level errors."""
    fig, (gain_axis, split_axis) = plt.subplots(1, 2, figsize=(8.2, 2.9), sharey=True)
    fig.subplots_adjust(left=.16, right=.98, bottom=.2, top=.78, wspace=.2)
    for ax, title in zip((gain_axis, split_axis), ("(a)  Prediction gain", "(b)  Components of the gain")):
        ax.set_title(title, loc="left", fontweight="bold", pad=24)
        ax.axvline(0, color="#607481", linewidth=.8)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e0e5e8", linewidth=.7)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
        ax.set_xlabel("MSE reduction (10⁻⁸ FPR²)")
    gain_axis.axvline(1, color="#6d777d", linestyle="--", linewidth=1)
    gain_axis.set_xlim(-.45, 3.3)
    split_axis.set_xlim(-.8, 3.25)
    gain_axis.set_yticks(list(reversed(range(len(rows)))),
                        [f"{r['model']}  {r['view']}" for r in rows])
    for i, r in enumerate(rows):
        y = len(rows) - 1 - i
        point, lower, upper = (float(r[k])*1e8 for k in ("gain", "bootstrap_p025", "bootstrap_p975"))
        gain_axis.errorbar(point, y, xerr=[[point-lower], [upper-point]], fmt="o", color=COLORS[0],
                           capsize=3, label="Matched" if i == 0 else None)
        gain_axis.scatter(float(r["shift_gain"])*1e8, y, marker="x", color=COLORS[1],
                          label="Shifted" if i == 0 else None)
        for k, label, color in zip(("centered_gain", "level_gain"), ("Key deviations", "Mean"), COLORS):
            value = float(r[k])*1e8
            split_axis.barh(y, value, color=color, height=.43, label=label if i == 0 else None)
            split_axis.text(value+(.05 if value >= 0 else -.05), y, f"{value:.2f}",
                            ha="left" if value >= 0 else "right", va="center", fontsize=8)
    for ax in (gain_axis, split_axis):
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.01), ncols=2, frameon=False, fontsize=8)
    save(fig, output, "Figure_2")


def figure_three(rows, output):
    """I plot the paired budget differences and keep gaps where either rule has a tie."""
    fig, axes = plt.subplots(2, 1, figsize=(7.4, 3.45), sharex=True)
    fig.subplots_adjust(left=.1, right=.97, bottom=.17, top=.88, hspace=.58)
    specs = (
        ("mean_event_difference", "(a)  Detections on each rule's own list"),
        ("common_list_rmse_difference", "(b)  Total-count RMSE on the binary list"),
    )
    for ax, (key, title) in zip(axes, specs):
        ax.set_title(title+" (T1 − B)", loc="left", fontweight="bold", pad=5)
        ax.axhline(0, color="#607481", linewidth=.8)
        ax.axvline(20, color="#607481", linewidth=.8, linestyle=":")
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e0e5e8", linewidth=.7)
        ax.set_ylabel("Events")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
        for i, view in enumerate(("V1", "V2")):
            panel = [r for r in rows if r["view"] == view]
            ax.plot([int(r["budget"]) for r in panel],
                    [float(r[key]) if r[key] else math.nan for r in panel],
                    color=COLORS[i], linestyle="-" if i == 0 else "--", label=view)
        ax.set_xlim(1, 191)
    axes[0].legend(loc="upper right", ncols=2, frameon=False, fontsize=8)
    axes[-1].set_xlabel("Number of keys inspected")
    save(fig, output, "Figure_3")


def save(fig, output, title):
    fig.savefig(output / (title + ".png"), dpi=180)
    fig.savefig(output / (title + ".pdf"), metadata={"Title": title})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="I read the two exported figure CSV files here.")
    parser.add_argument("--output", required=True, type=Path, help="I write the regenerated plots here.")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42})
    for idx, render in ((2, figure_two), (3, figure_three)):
        with (args.data / f"figure_{idx}_data.csv").open(encoding="utf-8", newline="") as handle:
            render(list(csv.DictReader(handle)), args.output)
    print("I rendered Figures 2 and 3 from the replayed data.")


if __name__ == "__main__":
    main()
