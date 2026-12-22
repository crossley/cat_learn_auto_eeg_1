#!/usr/bin/env python3
"""Plot matched train category-decoding peak and behavior summaries."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from figure_style import DAYS, DAY_COLORS, FIGURES_DIR, OUTPUT_DIR, setup_axis

AUC_LIMITS = (0.45, 0.80)


def correlation_label(x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    good = np.isfinite(x) & np.isfinite(y)
    if good.sum() < 3 or np.std(x[good]) == 0 or np.std(y[good]) == 0:
        return "r = n/a"
    return f"r = {np.corrcoef(x[good], y[good])[0, 1]:.2f}"


def save_mvpa_stim_locked_cat_peak_behavior_figure(
    output_dir=OUTPUT_DIR, figures_dir=FIGURES_DIR
):
    output_dir = Path(output_dir)
    figures_dir = Path(figures_dir)
    path = output_dir / "mvpa_stim_locked_cat_peak_behavior_subject_day.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Run mvpa_stim_locked_cat_peak_behavior_analysis.py first."
        )
    d = pd.read_csv(path)
    if d.empty:
        raise ValueError(f"Empty peak/behavior output: {path}")
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.2))
    for col_i, window in enumerate(["early", "late"]):
        g = d[d["window"] == window]
        means = g.groupby("day")["peak_auc"].mean().reindex(DAYS)
        sems = g.groupby("day")["peak_auc"].sem().reindex(DAYS)
        axes[0, col_i].errorbar(DAYS, means, yerr=sems, color="#303030", marker="o")
        axes[0, col_i].set_title(f"{window} peak AUC")
        axes[0, col_i].set_xlabel("day")
        axes[0, col_i].set_ylabel("peak AUC")
        axes[0, col_i].set_xticks(DAYS)
        axes[0, col_i].set_ylim(*AUC_LIMITS)
        setup_axis(axes[0, col_i])
        for day in DAYS:
            h = g[g["day"] == day]
            axes[1, col_i].scatter(
                h["window_auc"], h["accuracy"], color=DAY_COLORS[day],
                s=24, alpha=0.8, label=f"D{day}",
            )
        axes[1, col_i].set_title(
            f"{window} AUC vs accuracy, "
            f"{correlation_label(g['window_auc'], g['accuracy'])}"
        )
        axes[1, col_i].set_xlabel("window AUC")
        axes[1, col_i].set_ylabel("training accuracy")
        axes[1, col_i].set_xlim(*AUC_LIMITS)
        axes[1, col_i].set_ylim(0.45, 1.01)
        setup_axis(axes[1, col_i])
    axes[1, 1].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle("Experiment 1: Category Decoding Peaks and Behavior")
    fig.tight_layout()
    figure_path = figures_dir / "mvpa_stim_locked_cat_peak_and_behavior.png"
    fig.savefig(figure_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return figure_path


if __name__ == "__main__":
    save_mvpa_stim_locked_cat_peak_behavior_figure()
