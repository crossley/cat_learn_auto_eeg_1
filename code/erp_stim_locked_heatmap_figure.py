#!/usr/bin/env python3
"""Plot matched ERP channel-time heatmaps with cluster significance."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/xdg-cache")
os.environ.setdefault("MNE_DONTWRITE_HOME", "true")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd

from erp_stim_locked_cluster_analysis import (
    DAYS,
    EXPERIMENT,
    OUTPUT_DIR,
    load_subject_tensor,
)

PROJECT_DIR = Path(__file__).resolve().parent.parent
FIGURES_DIR = PROJECT_DIR / "figures"
ERP_LIMIT_UV = 10.0
DAY_DIFFERENCE_LIMIT_UV = 6.0


def require_csv(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Missing ERP cluster output: {path}. "
            "Run code/erp_stim_locked_cluster_analysis.py first."
        )
    d = pd.read_csv(path)
    if d.empty:
        raise ValueError(f"Empty ERP cluster output: {path}")
    return d


def scalp_order(channels):
    montage = mne.channels.make_standard_montage("biosemi64")
    positions = montage.get_positions()["ch_pos"]
    missing = [ch for ch in channels if ch not in positions]
    if missing:
        raise ValueError(f"Channels missing from BioSemi64 montage: {missing}")
    # Anterior to posterior, then left to right within nearby anterior levels.
    return sorted(channels, key=lambda ch: (-round(positions[ch][1], 3), positions[ch][0]))


def plot_sensor_key(ax, channels):
    info = mne.create_info(channels, 128.0, ch_types="eeg")
    info.set_montage(mne.channels.make_standard_montage("biosemi64"))
    mne.viz.plot_sensors(info, kind="topomap", axes=ax, show_names=False, show=False)
    ax.set_box_aspect(1)
    ax.set_title("BioSemi64 sensor layout")


def cluster_mask(cells, panel_filter, plot_channels, times):
    d = cells.copy()
    for column, value in panel_filter.items():
        d = d[d[column] == value]
    table = d.pivot(index="channel", columns="time_s", values="significant")
    table = table.reindex(index=plot_channels, columns=times)
    if table.isna().any().any():
        raise ValueError(f"Incomplete cluster mask for {panel_filter}")
    return table.to_numpy(bool)


def draw_heatmap(ax, matrix_uv, mask, times, title, limit, show_y=False):
    im = ax.imshow(
        matrix_uv,
        origin="upper",
        aspect="auto",
        interpolation="nearest",
        extent=[times[0], times[-1], matrix_uv.shape[0] - 0.5, -0.5],
        cmap="RdBu_r",
        vmin=-limit,
        vmax=limit,
    )
    if np.any(mask):
        ax.contour(
            times,
            np.arange(matrix_uv.shape[0]),
            mask.astype(float),
            levels=[0.5],
            colors="black",
            linewidths=0.7,
        )
    ax.axvline(0, color="black", linewidth=0.7, linestyle=":")
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("time from stimulus (s)")
    if show_y:
        tick_idx = np.arange(0, matrix_uv.shape[0], 4)
        ax.set_yticks(tick_idx)
        ax.set_yticklabels([ax._plot_channels[i] for i in tick_idx], fontsize=6)
        ax.set_ylabel("channel (anterior to posterior)")
    else:
        ax.set_yticks([])
    return im


def save_erp_stim_locked_heatmap_figures(
    output_dir: Path | str = OUTPUT_DIR,
    figures_dir: Path | str = FIGURES_DIR,
):
    output_dir = Path(output_dir)
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    _, channels, times, tensor = load_subject_tensor(output_dir)
    plot_channels = scalp_order(channels)
    picks = [channels.index(ch) for ch in plot_channels]
    mean_uv = np.mean(tensor, axis=0)[:, picks, :] * 1e6
    day_cells = require_csv(output_dir / "erp_stim_train_cluster_cells.csv")
    diff_cells = require_csv(
        output_dir / "erp_stim_train_day_difference_cluster_cells.csv"
    )

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.2), constrained_layout=True)
    axes = axes.ravel()
    plot_sensor_key(axes[0], channels)
    im = None
    for ax, day_i, day in zip(axes[1:], range(len(DAYS)), DAYS):
        ax._plot_channels = plot_channels
        mask = cluster_mask(day_cells, {"day": day}, plot_channels, times)
        im = draw_heatmap(
            ax, mean_uv[day_i], mask, times, f"Day {day}", ERP_LIMIT_UV,
            show_y=(day_i in [0, 2]),
        )
    fig.colorbar(im, ax=axes[1:].tolist(), label="amplitude (uV)", shrink=0.82)
    fig.suptitle(
        f"Experiment {EXPERIMENT}: Stimulus-Locked Training ERP\n"
        "black outlines: cluster FWER p < .05 across day panels"
    )
    day_path = figures_dir / "erp_grand_average_stim_train_all_heatmap_cluster.png"
    fig.savefig(day_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(5, 5, figsize=(17, 13), constrained_layout=True)
    im = None
    for row_i, day_a in enumerate(DAYS):
        for col_i, day_b in enumerate(DAYS):
            ax = axes[row_i, col_i]
            if col_i <= row_i:
                ax.axis("off")
                continue
            ax._plot_channels = plot_channels
            mask = cluster_mask(
                diff_cells, {"day_a": day_a, "day_b": day_b}, plot_channels, times
            )
            im = draw_heatmap(
                ax,
                mean_uv[row_i] - mean_uv[col_i],
                mask,
                times,
                f"D{day_a} - D{day_b}",
                DAY_DIFFERENCE_LIMIT_UV,
                show_y=(col_i == row_i + 1),
            )
    active_axes = [ax for ax in axes.ravel() if ax.axison]
    fig.colorbar(im, ax=active_axes, label="amplitude difference (uV)", shrink=0.78)
    fig.suptitle(
        f"Experiment {EXPERIMENT}: Training ERP Day Differences\n"
        "black outlines: cluster FWER p < .05 across all day-pair panels"
    )
    diff_path = figures_dir / "erp_grand_average_stim_day_difference_train_heatmap_cluster.png"
    fig.savefig(diff_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"[ERP heatmap] wrote {day_path}", flush=True)
    print(f"[ERP heatmap] wrote {diff_path}", flush=True)
    return day_path, diff_path


if __name__ == "__main__":
    save_erp_stim_locked_heatmap_figures()
