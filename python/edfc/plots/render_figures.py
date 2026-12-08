"""Render deterministic SVGs from release evidence extracted from archived summaries."""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "svg.hashsalt": "edfc-v1",
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.labelcolor": "#1d354b",
    "text.color": "#1d354b",
    "figure.facecolor": "#f9fbfd",
    "axes.facecolor": "#f9fbfd",
})
BLUE, GREEN, GRID = "#34649c", "#27816e", "#dce5ee"


def finish(fig, ax, file):
    ax.grid(axis="y", color=GRID, linewidth=0.65)
    ax.set_axisbelow(True)
    ax.spines[["left", "bottom"]].set_color(GRID)
    fig.savefig(file, format="svg", bbox_inches="tight", metadata={"Date": None})
    svg = file.read_text(encoding="utf-8")
    file.write_text("\n".join(line.rstrip() for line in svg.splitlines())+"\n", encoding="utf-8", newline="\n")
    plt.close(fig)


def bars(rows, columns, labels, y_label, title, file):
    fig, ax = plt.subplots(figsize=(8.1, 3.7), layout="constrained")
    x = np.arange(len(rows))
    for i, (key, label, color) in enumerate(zip(columns, labels, (BLUE, GREEN))):
        values = [r[key] for r in rows]
        if not np.all(np.isfinite(values)):
            raise ValueError("cannot chart missing or non-finite result")
        ax.bar(x+(i-.5)*.31, values, .31, label=label, color=color)
    ax.set_xticks(x, [r["label"].replace(" ", "\n", 1) for r in rows])
    ax.set_ylabel(y_label)
    ax.set_title(title, loc="left", fontweight="bold", pad=13)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5,-0.16), frameon=False, ncol=2)
    finish(fig, ax, file)


def paired_controls(rows, file):
    # Separate axes: inventory and rotor objectives use different cost units.
    fig, axes = plt.subplots(1, len(rows), figsize=(8.1, 2.65), layout="constrained")
    for ax, row in zip(axes, rows):
        mean, (lo, hi) = row["delta"], row["ci"]
        ax.axvline(0, color="#1d354b", linewidth=1, linestyle="--")
        ax.errorbar(mean, 0, xerr=[[mean-lo],[hi-mean]], fmt="o",
                    color=GREEN, capsize=5, linewidth=2)
        left,right=min(0,lo),max(0,hi)
        extra=(right-left)*.15
        ax.set_xlim(left-extra,right+extra)
        ax.set_yticks([])
        ax.set_ylim(-.6,.6)
        ax.set_xlabel("Paired mean cost change")
        ax.set_title(row["label"], loc="left", fontweight="bold")
        ax.grid(axis="x", color=GRID, linewidth=.6)
    fig.suptitle("Intensity-aware minus nominal MPC (95% paired intervals)",
                 fontweight="bold")
    finish(fig, axes[0], file)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=Path("reports/display.json"))
    parser.add_argument("--output", type=Path, default=Path("website/assets"))
    args = parser.parse_args()
    result = json.loads(args.evidence.read_text(encoding="utf-8"))
    args.output.mkdir(parents=True, exist_ok=True)
    bars(result["filter"], ("kf","pf"), ("Async Kalman","Particle filter"),
         "Mean per-trial state RMSE", "Asynchronous filter comparison", args.output/"filter.svg")
    paired_controls(result["control"], args.output/"control.svg")


if __name__ == "__main__":
    main()
