from pathlib import Path
import sys

import mne
import numpy as np

CODE_DIR = Path(__file__).resolve().parents[1] / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from erp_stim_locked_cluster_analysis import panel_adjacency
from erp_stim_locked_heatmap_figure import scalp_order
from mvpa_stim_locked_cat_tg_analysis import process_cross_day_pair


def test_biosemi_panel_adjacency_and_plot_order():
    channels = mne.channels.make_standard_montage("biosemi64").ch_names
    adjacency = panel_adjacency(channels, n_times=3, n_panels=2)
    assert adjacency.shape == (len(channels) * 6, len(channels) * 6)
    ordered = scalp_order(channels)
    assert len(ordered) == 64
    assert set(ordered) == set(channels)


def test_same_day_tg_is_cross_validated(tmp_path):
    rng = np.random.default_rng(7)
    x = rng.normal(size=(20, 3, 5))
    y = np.repeat([0, 1], 10)
    cache = tmp_path / "session.npz"
    np.savez(
        cache,
        X=x,
        y=y,
        t=np.linspace(-0.2, 0.8, 5),
        ch_names=np.array(["Fz", "Cz", "Pz"]),
    )
    item = {
        "subject": 1,
        "train_day": 1,
        "test_day": 1,
        "train_session_file": "synthetic",
        "test_session_file": "synthetic",
        "train_cache_path": str(cache),
        "test_cache_path": str(cache),
        "pair_seed": 3,
    }
    result = process_cross_day_pair(item, random_state=42)
    assert result["ok"]
    assert result["row"]["evaluation"] == "cross_validated"
    assert result["mat"].shape == (5, 5)
