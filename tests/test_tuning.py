"""Smoke test for grid_search and rank_aggregate."""

import pandas as pd

from ei_onset import GroundTruth, grid_search
from ei_onset.tuning import rank_aggregate


def test_grid_search_returns_one_row_per_combo(synthetic_raw):
    truth = GroundTruth(
        seizure_id="sz_001",
        thalamic_order=[frozenset({"LANT"})],
        thalamic_onset="LANT",
        thalamic_onset_timing_s=15.0,
        channel_map={"LANT": ["A1"]},
    )
    df = grid_search(
        synthetic_raw, truth,
        param_grid={"threshold": [5.0, 20.0], "bias": [0.1]},
        metric_names=["thalamic_onset_timing_within5s"],
    )
    assert len(df) == 2


def test_rank_aggregate_orders_by_mean_rank():
    df = pd.DataFrame({
        "threshold": [10, 20, 30],
        "metric_a": [0.9, 0.5, 0.1],
        "metric_b": [0.2, 0.8, 0.5],
    })
    out = rank_aggregate(df, ["metric_a", "metric_b"], param_cols=["threshold"])
    assert "mean_rank" in out.columns
    assert list(out["mean_rank"]) == sorted(out["mean_rank"])
