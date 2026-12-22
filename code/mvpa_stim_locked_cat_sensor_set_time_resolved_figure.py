#!/usr/bin/env python3
"""Plot Experiment 1 category decoding in matched EEG sensor sets."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from figure_style import DAYS, DAY_COLORS, FIGURES_DIR, setup_axis
from mvpa_stim_locked_cat_time_resolved_analysis import OUTPUT_DIR

PANELS = [("all", "All sensors"), ("visual", "Visual"), ("central", "Central"), ("frontal", "Frontal")]
AUC_LIMITS = (0.45, 0.70)


def sem(values):
    values = np.asarray(values, float)
    return float(np.std(values, ddof=1) / np.sqrt(len(values))) if len(values) > 1 else np.nan


def load_matched_sensor_rows(output_dir):
    output_dir = Path(output_dir)
    all_path = output_dir / "mvpa_stim_locked_cat_subject_day_timecourse.csv"
    roi_path = output_dir / "mvpa_stim_locked_cat_roi_subject_day_timecourse.csv"
    if not all_path.exists() or not roi_path.exists():
        raise FileNotFoundError(
            "Missing all-sensor or ROI MVPA output. Run the corresponding analyses first."
        )
    all_rows = pd.read_csv(all_path)
    all_rows["sensor_set"] = "all"
    roi_rows = pd.read_csv(roi_path).rename(columns={"roi": "sensor_set"})
    columns = ["subject", "day", "time_sec", "auc", "sensor_set"]
    return pd.concat([all_rows[columns], roi_rows[columns]], ignore_index=True)


def save_mvpa_stim_locked_cat_sensor_set_time_resolved_figures(
    output_dir=OUTPUT_DIR, figures_dir=FIGURES_DIR
):
    d = load_matched_sensor_rows(output_dir)
    summary = d.groupby(["sensor_set", "day", "time_sec"], as_index=False).agg(
        auc_mean=("auc", "mean"), auc_sem=("auc", sem), n_subjects=("subject", "nunique")
    )
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.2), sharey=True)
    for ax, (sensor_set, title) in zip(axes.ravel(), PANELS):
        for day in DAYS:
            g = summary[(summary["sensor_set"] == sensor_set) & (summary["day"] == day)]
            g = g.sort_values("time_sec")
            ax.plot(g["time_sec"], g["auc_mean"], color=DAY_COLORS[day], linewidth=2, label=f"D{day}")
            ax.fill_between(
                g["time_sec"], g["auc_mean"] - g["auc_sem"],
                g["auc_mean"] + g["auc_sem"], color=DAY_COLORS[day], alpha=0.14,
            )
        ax.axhline(0.5, color="0.25", linewidth=0.8)
        ax.axvline(0, color="0.35", linewidth=0.8)
        ax.set_ylim(*AUC_LIMITS)
        ax.set_title(title)
        ax.set_xlabel("time from stimulus (s)")
        ax.set_ylabel("AUC")
        setup_axis(ax)
    axes.ravel()[-1].legend(frameon=False, loc="upper left")
    fig.suptitle("Experiment 1: Stimulus-Locked Train Category Decoding by Sensor Set")
    fig.tight_layout()
    path = Path(figures_dir) / "mvpa_stim_locked_cat_sensor_set_train_auc.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return [path]


if __name__ == "__main__":
    save_mvpa_stim_locked_cat_sensor_set_time_resolved_figures()
