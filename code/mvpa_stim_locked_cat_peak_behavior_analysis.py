#!/usr/bin/env python3
"""Summarize train category-decoding peaks, windows, and behavior."""

from pathlib import Path

import numpy as np
import pandas as pd

from load_project_data import load_sessions

PROJECT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_DIR / "output"
WINDOWS = {"early": (0.06, 0.18), "late": (0.40, 0.60)}


def run_mvpa_stim_locked_cat_peak_behavior_analysis(output_dir=OUTPUT_DIR):
    output_dir = Path(output_dir)
    source = output_dir / "mvpa_stim_locked_cat_subject_day_timecourse.csv"
    if not source.exists():
        raise FileNotFoundError(
            f"Missing {source}. Run the sensor-set MVPA analysis first."
        )
    d = pd.read_csv(source)
    if d.empty:
        raise ValueError("No all-sensor train MVPA rows")
    timecourse = (
        d.groupby(["subject", "day", "time_sec"], as_index=False)["auc"]
        .mean()
        .sort_values(["subject", "day", "time_sec"])
    )
    accuracy_rows = []
    for item in load_sessions(load_epochs=False):
        beh = item["beh"]
        train = beh
        if train.empty:
            continue
        accuracy_rows.append(
            {
                "subject": int(item["subject"]),
                "day": int(item["day"]),
                "accuracy": float(
                    np.mean(train["fb"].astype(str).str.lower() == "correct")
                ),
            }
        )
    accuracy = pd.DataFrame(accuracy_rows)
    rows = []
    for (subject, day), g in timecourse.groupby(["subject", "day"]):
        match = accuracy[(accuracy["subject"] == subject) & (accuracy["day"] == day)]
        if len(match) != 1:
            raise ValueError(f"Missing or duplicate behavior for subject={subject}, day={day}")
        for window, (start, stop) in WINDOWS.items():
            h = g[(g["time_sec"] >= start) & (g["time_sec"] <= stop)]
            if h.empty:
                raise ValueError(f"No MVPA samples in {window} window")
            peak_i = h["auc"].idxmax()
            rows.append(
                {
                    "subject": int(subject),
                    "day": int(day),
                    "window": window,
                    "window_start_sec": start,
                    "window_end_sec": stop,
                    "window_auc": float(h["auc"].mean()),
                    "peak_auc": float(h.loc[peak_i, "auc"]),
                    "peak_time_sec": float(h.loc[peak_i, "time_sec"]),
                    "accuracy": float(match["accuracy"].iloc[0]),
                }
            )
    out = pd.DataFrame(rows).sort_values(["subject", "day", "window"])
    path = output_dir / "mvpa_stim_locked_cat_peak_behavior_subject_day.csv"
    out.to_csv(path, index=False)
    return path


if __name__ == "__main__":
    run_mvpa_stim_locked_cat_peak_behavior_analysis()
