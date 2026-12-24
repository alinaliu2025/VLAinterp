"""
Step 4: the three figures (CPU).

    python position_vs_task/plot.py --out_dir runs/run11

Reads strength.csv, probe.csv and actions.csv. Writes plots/strength.png,
plots/probe.png and plots/first_action.png. Stops if predictions.md is blank.
"""

import argparse
import csv
import os

import numpy as np

import common
from experiments import DIM_COLORS, GRID, INK, MUTED, save_fig

PANELS = [("1", "Slot 1 (predicts x)"), ("2", "Slot 2 (predicts y)"),
          ("image", "Image token average")]


def read_columns(path):
    """{slot: {column: array over layers}}; empty cells become nan."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    return {slot: {c: np.array([float(r[c] or "nan") for r in rows if r["slot"] == slot])
                   for c in rows[0] if c != "slot"} for slot in common.SLOTS}


def panels(n, title, ylabel, xlabel, sharey=True):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, n, figsize=(4.4 * n, 4.4), sharey=sharey)
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, color=INK)
    for ax in axes:
        ax.grid(True, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(MUTED)
        ax.tick_params(colors=MUTED)
        ax.set_xlabel(xlabel, color=MUTED)
    axes[0].set_ylabel(ylabel, color=MUTED)
    return fig, axes


def plot_strength(data, path, suffix=""):
    kind = "raw, not standardized" if suffix else "standardized"
    fig, axes = panels(3, f"How strongly each layer depends on the task and on the bowl position ({kind})",
                       "strength (log scale)", "decoder layer")
    for ax, (slot, name) in zip(axes, PANELS):
        d = data[slot]
        ax.set_yscale("log")
        for key, color in (("task", DIM_COLORS[0]), ("position", DIM_COLORS[1])):
            if np.isnan(d[f"{key}_strength{suffix}"]).all():
                ax.text(0.03, 0.97, f"No {key} line: image tokens come before\n"
                        "the instruction, so they cannot depend on it.",
                        transform=ax.transAxes, va="top", fontsize=8, color=INK)
                continue
            ax.fill_between(d["layer"], d[f"{key}_lo{suffix}"], d[f"{key}_hi{suffix}"],
                            color=color, alpha=0.15, linewidth=0)
            ax.plot(d["layer"], d[f"{key}_strength{suffix}"], color=color, linewidth=2, label=key)
        ax.set_title(name, loc="left", fontsize=10, color=INK)
    low = min(0.7, axes[0].get_ylim()[0])
    for ax, (slot, _) in zip(axes, PANELS):
        d = data[slot]
        ax.fill_between(d["layer"], low, d[f"position_null95{suffix}"], color=MUTED, alpha=0.25,
                        linewidth=0, label="no position effect\n(95% of shuffles)")
    axes[0].set_ylim(bottom=low)
    axes[0].legend(frameon=False, fontsize=8, labelcolor=INK)
    fig.text(0.01, 0.005, "Bands: approximate 95%, resampling the 10 scenes. "
             "Strength near 1 = no detectable effect.", fontsize=8, color=MUTED)
    fig.subplots_adjust(bottom=0.2)
    save_fig(fig, path)


def plot_probe(data, path):
    fig, axes = panels(3, "Can a linear probe read the bowl position at positions it never saw?",
                       "R2 on held-out positions", "decoder layer")
    for ax, (slot, name) in zip(axes, PANELS):
        d = data[slot]
        ax.axhline(0, color=MUTED, linewidth=0.8)
        for key, color in (("x", DIM_COLORS[0]), ("y", DIM_COLORS[1])):
            ax.fill_between(d["layer"], d[f"r2_{key}_lo"], d[f"r2_{key}_hi"],
                            color=color, alpha=0.15, linewidth=0)
            ax.plot(d["layer"], d[f"r2_{key}"], color=color, linewidth=2, label=f"bowl {key}")
            ax.plot(d["layer"], d[f"r2_{key}_shuffled"], color=color, linewidth=1.2,
                    linestyle=(0, (4, 2)), label=f"bowl {key}, shuffled")
        ax.set_title(name, loc="left", fontsize=10, color=INK)
    lows = [data[s][f"r2_{k}{e}"].min() for s, _ in PANELS for k in "xy" for e in ("", "_shuffled")]
    axes[0].set_ylim(max(-1.5, min(lows) - 0.1), 1.05)
    axes[0].legend(frameon=False, fontsize=8, labelcolor=INK)
    save_fig(fig, path)


def plot_first_action(path_in, path):
    with open(path_in, newline="") as f:
        rows = list(csv.DictReader(f))
    tasks = list(dict.fromkeys(r["task"] for r in rows))
    fig, axes = panels(2, "Does the first action follow the bowl? (lines: task means)",
                       "predicted movement (action units)", "", sharey=False)
    for ax, k in zip(axes, "xy"):
        for i, (task, color) in enumerate(zip(tasks, DIM_COLORS)):
            sel = [r for r in rows if r["task"] == task]
            bowl = 100 * np.array([float(r[f"{k}_actual"]) for r in sel])
            act = np.array([float(r[f"action_{k}"]) for r in sel])
            pos = np.array([int(r["pos_id"]) for r in sel])
            step = pos // 3 if k == "x" else pos % 3          # which of the 3 grid lines
            ax.scatter(bowl + 0.12 * (i - 1), act, s=14, color=color, alpha=0.35, linewidths=0)
            ax.plot([bowl[step == g].mean() for g in range(3)],
                    [act[step == g].mean() for g in range(3)],
                    color=color, linewidth=2, marker="o", markersize=7,
                    markeredgecolor="white", label=task)
        ax.set_xlabel(f"bowl {k} (cm)", color=MUTED)
        ax.set_title(f"{k} movement", loc="left", fontsize=10, color=INK)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", ncols=3, frameon=False,
               fontsize=9, labelcolor=INK)
    save_fig(fig, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()
    with open(os.path.join(common.HERE, "predictions.md")) as f:
        if "______" in f.read():
            raise SystemExit("Fill in position_vs_task/predictions.md before looking at the plots.")
    out = os.path.join(args.out_dir, "plots")
    os.makedirs(out, exist_ok=True)
    strength = read_columns(os.path.join(args.out_dir, "strength.csv"))
    plot_strength(strength, os.path.join(out, "strength.png"))
    plot_strength(strength, os.path.join(out, "strength_raw.png"), "_raw")
    plot_probe(read_columns(os.path.join(args.out_dir, "probe.csv")), os.path.join(out, "probe.png"))
    plot_first_action(os.path.join(args.out_dir, "actions.csv"), os.path.join(out, "first_action.png"))


if __name__ == "__main__":
    main()
