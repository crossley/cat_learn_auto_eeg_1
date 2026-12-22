#!/usr/bin/env python3
"""Cluster permutation tests for train stimulus-locked ERP heatmaps."""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MNE_DONTWRITE_HOME", "true")
os.environ.setdefault("NUMBA_DISABLE_JIT", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/xdg-cache")

import mne
import numpy as np
import pandas as pd
from scipy import sparse, stats

PROJECT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_DIR / "output"
EXPERIMENT = 1
TARGET_SFREQ = 128.0
N_PERMUTATIONS = 5000
CLUSTER_FORMING_ALPHA = 0.05
CLUSTER_ALPHA = 0.05
RANDOM_STATE = 42
CHUNKSIZE = 500_000
DAYS = [1, 2, 3, 4, 5]


def source_paths(output_dir: Path):
    return (
        output_dir / "erp_grand_average_subject_day_all.csv",
        output_dir / "erp_grand_average_by_day_lock_condition.csv",
    )


def select_train_rows(df: pd.DataFrame) -> pd.Series:
    return (
        (df["lock_type"] == "stim")
        & (df["condition"] == "all")
    )


def analysis_grid(grand_path: Path):
    grand = pd.read_csv(grand_path)
    d = grand.loc[select_train_rows(grand)].copy()
    if d.empty:
        raise ValueError("No stimulus/train/all ERP rows in grand-average output")
    channels = mne.channels.make_standard_montage("biosemi64").ch_names
    available = set(d["channel"].astype(str))
    missing = [ch for ch in channels if ch not in available]
    if missing:
        raise ValueError(f"Missing BioSemi64 channels: {missing}")
    full_times = np.sort(d["time_s"].unique().astype(float))
    step = int(round((1.0 / np.median(np.diff(full_times))) / TARGET_SFREQ))
    if step < 1:
        raise ValueError("ERP sampling frequency is below target sampling frequency")
    times = full_times[::step]
    return channels, times


def load_subject_tensor(output_dir: Path):
    subject_path, grand_path = source_paths(output_dir)
    if not subject_path.exists() or not grand_path.exists():
        raise FileNotFoundError(
            "Missing ERP outputs. Run code/erp_grand_average_analysis.py first."
        )
    channels, times = analysis_grid(grand_path)
    time_set = set(times.tolist())
    usecols = [
        "subject", "day", "lock_type", "condition",
        "channel", "time_s", "amplitude_v",
    ]
    frames = []
    for chunk in pd.read_csv(subject_path, usecols=usecols, chunksize=CHUNKSIZE):
        keep = select_train_rows(chunk) & chunk["time_s"].isin(time_set)
        if keep.any():
            frames.append(chunk.loc[keep, ["subject", "day", "channel", "time_s", "amplitude_v"]])
    if not frames:
        raise ValueError("No subject-level stimulus/train/all ERP rows")
    d = pd.concat(frames, ignore_index=True)
    counts = d.groupby("subject")["day"].nunique()
    subjects = sorted(counts[counts == len(DAYS)].index.astype(int).tolist())
    if len(subjects) < 2:
        raise ValueError("Fewer than two subjects have all five ERP days")
    d = d[d["subject"].isin(subjects)]
    index = pd.MultiIndex.from_product(
        [subjects, DAYS, channels, times],
        names=["subject", "day", "channel", "time_s"],
    )
    values = d.set_index(["subject", "day", "channel", "time_s"])["amplitude_v"]
    values = values.reindex(index)
    if values.isna().any():
        bad = values[values.isna()].index[0]
        raise ValueError(f"Incomplete ERP subject tensor at {bad}")
    tensor = values.to_numpy(float).reshape(
        len(subjects), len(DAYS), len(channels), len(times)
    )
    return subjects, channels, times, tensor


def panel_adjacency(channels, n_times, n_panels):
    info = mne.create_info(channels, TARGET_SFREQ, ch_types="eeg")
    info.set_montage(mne.channels.make_standard_montage("biosemi64"))
    sensor_adjacency, adjacency_channels = mne.channels.find_ch_adjacency(info, "eeg")
    if adjacency_channels != list(channels):
        raise ValueError("MNE channel adjacency order does not match ERP channel order")
    one_panel = mne.stats.combine_adjacency(n_times, sensor_adjacency)
    return sparse.block_diag([one_panel] * n_panels, format="coo")


def run_family(x, panels, channels, times, family):
    # MNE adjacency is time-major, then channel; input is rearranged to match.
    x = np.asarray(x, float).transpose(0, 1, 3, 2)
    n_subjects, n_panels, n_times, n_channels = x.shape
    flat = x.reshape(n_subjects, -1)
    threshold = float(stats.t.ppf(1.0 - CLUSTER_FORMING_ALPHA / 2.0, n_subjects - 1))
    adjacency = panel_adjacency(channels, n_times, n_panels)
    t_obs, clusters, cluster_p, _ = mne.stats.permutation_cluster_1samp_test(
        flat,
        threshold=threshold,
        n_permutations=N_PERMUTATIONS,
        tail=0,
        adjacency=adjacency,
        out_type="indices",
        seed=RANDOM_STATE,
        n_jobs=1,
        verbose=True,
    )
    cluster_id = np.full(flat.shape[1], -1, dtype=int)
    cluster_p_cell = np.full(flat.shape[1], np.nan, dtype=float)
    for cid, (indices,) in enumerate(clusters):
        cluster_id[indices] = cid
        cluster_p_cell[indices] = float(cluster_p[cid])
    rows = []
    for panel_i, panel in enumerate(panels):
        offset = panel_i * n_times * n_channels
        for time_i, time_s in enumerate(times):
            for channel_i, channel in enumerate(channels):
                flat_i = offset + time_i * n_channels + channel_i
                rows.append(
                    {
                        "family": family,
                        **panel,
                        "channel": channel,
                        "time_s": float(time_s),
                        "t_value": float(t_obs[flat_i]),
                        "cluster_id": int(cluster_id[flat_i]),
                        "cluster_p": float(cluster_p_cell[flat_i]),
                        "significant": bool(
                            np.isfinite(cluster_p_cell[flat_i])
                            and cluster_p_cell[flat_i] < CLUSTER_ALPHA
                        ),
                        "n_subjects": n_subjects,
                    }
                )
    cluster_rows = []
    for cid, p_value in enumerate(cluster_p):
        idx = clusters[cid][0]
        cluster_rows.append(
            {
                "family": family,
                "cluster_id": cid,
                "cluster_p": float(p_value),
                "significant": bool(p_value < CLUSTER_ALPHA),
                "n_cells": int(len(idx)),
                "cluster_mass": float(np.sum(np.abs(t_obs[idx]))),
                "n_subjects": n_subjects,
            }
        )
    return pd.DataFrame(rows), pd.DataFrame(cluster_rows)


def run_erp_stim_locked_cluster_analysis(output_dir: Path | str = OUTPUT_DIR):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    subjects, channels, times, tensor = load_subject_tensor(output_dir)

    day_panels = [{"day": day, "day_a": day, "day_b": 0} for day in DAYS]
    day_cells, day_clusters = run_family(
        tensor, day_panels, channels, times, "train_day_against_zero"
    )

    contrasts = []
    contrast_panels = []
    for day_a_i, day_a in enumerate(DAYS):
        for day_b_i, day_b in enumerate(DAYS):
            if day_b_i <= day_a_i:
                continue
            contrasts.append(tensor[:, day_a_i] - tensor[:, day_b_i])
            contrast_panels.append({"day": 0, "day_a": day_a, "day_b": day_b})
    contrast_tensor = np.stack(contrasts, axis=1)
    diff_cells, diff_clusters = run_family(
        contrast_tensor,
        contrast_panels,
        channels,
        times,
        "train_day_difference",
    )

    day_cells.to_csv(output_dir / "erp_stim_train_cluster_cells.csv", index=False)
    day_clusters.to_csv(output_dir / "erp_stim_train_clusters.csv", index=False)
    diff_cells.to_csv(output_dir / "erp_stim_train_day_difference_cluster_cells.csv", index=False)
    diff_clusters.to_csv(output_dir / "erp_stim_train_day_difference_clusters.csv", index=False)
    parameters = {
        "experiment": EXPERIMENT,
        "subjects": subjects,
        "n_subjects": len(subjects),
        "days": DAYS,
        "target_sfreq": TARGET_SFREQ,
        "n_permutations": N_PERMUTATIONS,
        "cluster_forming_alpha_two_sided": CLUSTER_FORMING_ALPHA,
        "cluster_alpha": CLUSTER_ALPHA,
        "random_state": RANDOM_STATE,
        "correction": "shared max-cluster null across panels within each family",
    }
    (output_dir / "erp_stim_train_cluster_parameters.json").write_text(
        json.dumps(parameters, indent=2) + "\n"
    )
    return day_cells, diff_cells


if __name__ == "__main__":
    run_erp_stim_locked_cluster_analysis()
