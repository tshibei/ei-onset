"""Smoke test for grid_search and rank_aggregate."""

import numpy as np
import pandas as pd

from ei_onset import GroundTruth, grid_search
from ei_onset.tuning import best_params, rank_aggregate


def test_grid_search_returns_one_row_per_combo(synthetic_raw):
    truth = GroundTruth(
        seizure_id="sz_001",
        thalamic_order=[frozenset({"L_thal_ant"})],
        thalamic_onset_timing_s=15.0,
        channel_map={"L_thal_ant": ["A1"]},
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


def test_rank_aggregate_skips_nan_metric_in_mean():
    # metric_b is NaN for the second combo: its mean_rank uses metric_a only.
    df = pd.DataFrame({
        "threshold": [10, 20, 30],
        "metric_a": [0.1, 0.9, 0.5],
        "metric_b": [0.5, np.nan, 0.2],
    })
    out = rank_aggregate(df, ["metric_a", "metric_b"], param_cols=["threshold"])
    row = out[out["threshold"] == 20].iloc[0]
    # metric_a=0.9 is the best (rank 1, descending); metric_b is NaN -> skipped.
    assert row["rank_metric_a"] == 1.0
    assert pd.isna(row["rank_metric_b"])
    assert row["mean_rank"] == 1.0


def test_rank_aggregate_lower_is_better():
    df = pd.DataFrame({
        "threshold": [10, 20],
        "mae": [2.0, 1.0],  # lower is better -> threshold=20 wins
    })
    out = rank_aggregate(
        df, ["mae"], param_cols=["threshold"], lower_is_better={"mae"}
    )
    assert out.iloc[0]["threshold"] == 20


def test_best_params_returns_top_row():
    df = pd.DataFrame({
        "threshold": [10, 20, 30],
        "metric_a": [0.9, 0.5, 0.1],
        "metric_b": [0.2, 0.8, 0.5],
    })
    out = rank_aggregate(df, ["metric_a", "metric_b"], param_cols=["threshold"])
    best = best_params(out, ["threshold"], ["metric_a", "metric_b"])
    assert best["threshold"] == out.iloc[0]["threshold"]
    assert best["mean_rank"] == out.iloc[0]["mean_rank"]
    assert "rank_metric_a" in best


def test_best_params_none_when_all_nan():
    df = pd.DataFrame({
        "threshold": [10, 20],
        "metric_a": [np.nan, np.nan],
    })
    out = rank_aggregate(df, ["metric_a"], param_cols=["threshold"])
    assert best_params(out, ["threshold"], ["metric_a"]) is None


def test_rank_aggregate_breaks_ties_by_bias_then_threshold():
    # Two candidates tied on every metric: the smallest bias wins (the
    # manuscript's rule), whatever order param_cols lists them in.
    df = pd.DataFrame({
        "bias": [1.0, 0.003],
        "threshold": [0.03, 10.0],
        "metric_a": [0.8, 0.8],
        "metric_b": [1.0, 1.0],
    })
    for param_cols in (["threshold", "bias"], ["bias", "threshold"]):
        out = rank_aggregate(df, ["metric_a", "metric_b"], param_cols=param_cols)
        assert out["mean_rank"].iloc[0] == out["mean_rank"].iloc[1]
        best = best_params(out, param_cols, ["metric_a", "metric_b"])
        assert (best["bias"], best["threshold"]) == (0.003, 10.0)


def test_rank_aggregate_breaks_bias_ties_by_threshold():
    df = pd.DataFrame({
        "bias": [0.01, 0.01],
        "threshold": [3.0, 0.3],
        "metric_a": [0.5, 0.5],
    })
    out = rank_aggregate(df, ["metric_a"], param_cols=["threshold", "bias"])
    assert out["threshold"].tolist() == [0.3, 3.0]
