"""Hyperparameter search via rank aggregation of clinician metrics."""

from itertools import product

import pandas as pd

from .bartolomei import detect_onsets
from .evaluation import GroundTruth, evaluate


def grid_search(
    raw,
    truth: GroundTruth,
    param_grid: dict[str, list],
    metric_names: list[str],
    *,
    primary_metric: str | None = None,
) -> pd.DataFrame:
    """Run detection across a parameter grid; one row per parameter combo."""
    keys = list(param_grid)
    rows = []
    for values in product(*param_grid.values()):
        params = dict(zip(keys, values, strict=True))
        result = detect_onsets(raw, **params)
        scores = evaluate(result, truth, metric_names)
        rows.append({**params, **scores, "n_detections": len(result.detections)})
    df = pd.DataFrame(rows)
    if primary_metric:
        df = df.sort_values(primary_metric, ascending=False).reset_index(drop=True)
    return df


def rank_aggregate(
    df: pd.DataFrame, metric_names: list[str], *, param_cols: list[str]
) -> pd.DataFrame:
    """Aggregate ranks across metrics; lower mean_rank = better."""
    ranked = df.copy()
    for m in metric_names:
        ranked[f"rank_{m}"] = ranked[m].rank(ascending=False, method="min")
    ranked["mean_rank"] = ranked[[f"rank_{m}" for m in metric_names]].mean(axis=1)
    return ranked.sort_values("mean_rank").reset_index(drop=True)
