#!/usr/bin/env python3
"""Per-subject coincidence of neural restructuring block and behavioural GLC switch.

Reads the small link tables written by ``decision_bound_strategy_analysis.py``
and plots, subject by subject:

  A. Where the best neural (MVPA) discrete split-block localises, coloured by
     when the subject behaviourally switched to a 2-D GLC strategy.
  B. Neural best split-block against behavioural GLC switch-block, one point per
     subject, with the identity line and a Spearman correlation.
  C. The signed block distance (neural minus behavioural) across subjects.

This is a figure-only entry point. It performs no fitting and needs no EEG or
behavioural raw data, only the CSV outputs in ``output/``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

PROJECT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_DIR / "output"
FIGURES_DIR = PROJECT_DIR / "figures"

# Accumulated-block boundaries between the five EEG sessions.
DAY_BOUNDARIES = [5.5, 10.5, 15.5, 20.5]

# Consistent with decision_bound_mvpa_diagnostic_figure.py grouping colours.
GROUP_COLORS = {
    "day1_or_early": "#4c78a8",
    "later": "#f58518",
    "no_switch": "#9aa0a6",
}
GROUP_LABELS = {
    "day1_or_early": "behavioural switch ≤ block 5",
    "later": "behavioural switch > block 5",
    "no_switch": "no persistent GLC switch",
}
GROUP_ORDER = ["day1_or_early", "later", "no_switch"]


def require_csv(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Missing input: {path}. Run decision_bound_strategy_analysis.py first "
            "(it writes decision_bound_mvpa_switch_link.csv)."
        )
    d = pd.read_csv(path)
    if d.empty:
        raise ValueError(f"Empty input: {path}")
    return d


def panel_split_histogram(ax, link):
    edges = np.arange(0.5, 25.5, 1.0)
    bottom = np.zeros(len(edges) - 1)
    centers = np.arange(1, 25)
    for group in GROUP_ORDER:
        vals = link.loc[link["switch_group"] == group, "mvpa_best_split_block"]
        vals = vals[np.isfinite(vals)].to_numpy(float)
        counts, _ = np.histogram(vals, bins=edges)
        ax.bar(
            centers,
            counts,
            bottom=bottom,
            width=0.9,
            color=GROUP_COLORS[group],
            label=f"{GROUP_LABELS[group]} (n={int(counts.sum())})",
            edgecolor="white",
            linewidth=0.4,
        )
        bottom += counts
    ax.axvspan(0.5, 5.5, color="0.85", alpha=0.35, zorder=0)
    for boundary in DAY_BOUNDARIES:
        ax.axvline(boundary, color="0.6", linewidth=0.8, linestyle=":")
    ax.set_xlim(0.5, 24.5)
    ax.set_xlabel("Best neural (MVPA) discrete split-block")
    ax.set_ylabel("Number of subjects")
    ax.set_title("A. Where neural restructuring localises")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def panel_coincidence_scatter(ax, link):
    d = link[np.isfinite(link["strategy_switch_block"])].copy()
    x = d["strategy_switch_block"].to_numpy(float)
    y = d["mvpa_best_split_block"].to_numpy(float)
    rng = np.random.default_rng(0)
    jx = x + rng.uniform(-0.18, 0.18, size=len(x))
    jy = y + rng.uniform(-0.18, 0.18, size=len(y))
    colors = [GROUP_COLORS.get(g, "0.4") for g in d["switch_group"]]
    ax.plot([0.5, 24.5], [0.5, 24.5], color="0.6", linewidth=1.0, linestyle="--", zorder=0)
    ax.scatter(jx, jy, c=colors, s=48, edgecolor="white", linewidth=0.6, zorder=2)
    n_dropped = int(len(link) - len(d))
    title = "B. Neural vs behavioural transition"
    if len(d) >= 3 and np.ptp(x) > 0 and np.ptp(y) > 0:
        rho, p = spearmanr(x, y)
        title = f"B. Neural vs behavioural  (Spearman ρ={rho:.2f}, p={p:.3f})"
    ax.set_xlim(0.5, 24.5)
    ax.set_ylim(0.5, 24.5)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Behavioural GLC switch-block")
    ax.set_ylabel("Best neural split-block")
    ax.set_title(title, fontsize=11)
    if n_dropped:
        ax.text(
            0.98,
            0.02,
            f"{n_dropped} subject(s) without a\npersistent switch omitted",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=8,
            color="0.4",
        )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def panel_distance_histogram(ax, link):
    d = link[np.isfinite(link["block_distance"])]
    vals = d["block_distance"].to_numpy(float)
    edges = np.arange(np.floor(vals.min()) - 0.5, np.ceil(vals.max()) + 1.5, 1.0)
    ax.hist(vals, bins=edges, color="#54a24b", edgecolor="white", linewidth=0.4)
    ax.axvline(0.0, color="0.2", linewidth=1.2)
    median = float(np.median(vals))
    ax.axvline(median, color="#d9636b", linewidth=1.4, linestyle="--",
               label=f"median = {median:+.1f}")
    ax.set_xlabel("Block distance (neural − behavioural)")
    ax.set_ylabel("Number of subjects")
    ax.set_title("C. Signed neural–behavioural offset")
    ax.legend(frameon=False, fontsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def make_figure(output_dir=OUTPUT_DIR, figures_dir=FIGURES_DIR):
    output_dir = Path(output_dir)
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    link = require_csv(output_dir / "decision_bound_mvpa_switch_link.csv")

    required = {"subject", "mvpa_best_split_block", "strategy_switch_block",
                "block_distance", "switch_group"}
    missing = required - set(link.columns)
    if missing:
        raise ValueError(f"Link table is missing columns: {sorted(missing)}")

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6))
    panel_split_histogram(axes[0], link)
    panel_coincidence_scatter(axes[1], link)
    panel_distance_histogram(axes[2], link)
    fig.suptitle(
        f"Neural restructuring vs behavioural strategy switch (n={link['subject'].nunique()} subjects)",
        y=1.03,
        fontsize=13,
    )
    fig.tight_layout()
    fig_path = figures_dir / "decision_bound_mvpa_switch_link.png"
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[decision bound link] wrote {fig_path}", flush=True)
    return fig_path


def build_arg_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default=str(OUTPUT_DIR))
    parser.add_argument("--figures-dir", default=str(FIGURES_DIR))
    return parser


if __name__ == "__main__":
    args = build_arg_parser().parse_args()
    make_figure(output_dir=args.output_dir, figures_dir=args.figures_dir)
