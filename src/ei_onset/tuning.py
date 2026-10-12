"""Hyperparameter search via rank aggregation of clinician metrics."""

from itertools import product

import pandas as pd
from tqdm import tqdm

from .bartolomei import compute_energy_ratio, detect_from_energy_ratio
from .evaluation import GroundTruth, evaluate

# Grid keys that change the energy-ratio feature (so it must be recomputed);
# everything else (bias, threshold) only affects the cheap CUSUM.
_ER_PARAMS = ("window_sec", "step_sec")

# Tie-break priority among equal mean ranks: smallest bias (ν) first, then
# smallest threshold (λ), matching the manuscript's selection rule. Any other
# param columns follow in the order given.
_TIE_BREAK_ORDER = ("bias", "threshold")


def grid_search(
    raw,
    truth: GroundTruth,
    param_grid: dict[str, list],
    metric_names: list[str],
    *,
    progress: bool = True,
    start_sec: float | None = None,
    notch_freq: float | None = 60.0,
) -> pd.DataFrame:
    """Run detection across a parameter grid; one row per parameter combo.

    The energy ratio (the costly, parameter-free FFT step) is computed once per
    distinct feature config and reused across the sweep; only the cheap
    Page-Hinkley CUSUM reruns per ``(bias, threshold)``. When the grid sweeps
    only CUSUM params (the usual case) the energy ratio is computed exactly once.

    Rows are returned in grid order; ``rank_aggregate`` is what orders combos by
    quality. A combo that raises during detection or evaluation is recorded with
    NaN metric scores (and a logged warning) instead of aborting the whole sweep,
    so a single bad parameter set can't kill a cohort run.
    """
    keys = list(param_grid)
    combos = list(product(*param_grid.values()))
    er_cache: dict[tuple, object] = {}  # (window_sec, step_sec) -> EnergyRatio
    rows = []
    for values in tqdm(
        combos, desc=f"grid_search[{truth.seizure_id}]", disable=not progress
    ):
        params = dict(zip(keys, values, strict=True))
        er_kwargs = {k: params[k] for k in _ER_PARAMS if k in params}
        cusum_kwargs = {k: v for k, v in params.items() if k not in _ER_PARAMS}
        try:
            er_key = tuple(params.get(k) for k in _ER_PARAMS)
            if er_key not in er_cache:
                er_cache[er_key] = compute_energy_ratio(
                    raw, start_sec=start_sec, notch_freq=notch_freq, **er_kwargs
                )
            result = detect_from_energy_ratio(
                er_cache[er_key], start_sec=start_sec, **cusum_kwargs
            )
            scores = evaluate(result, truth, metric_names)
            n_detections = len(result.detections)
        except Exception as exc:
            tqdm.write(
                f"  WARNING: parameter combo {params} failed for seizure "
                f"{truth.seizure_id}: {exc}"
            )
            scores = {m: float("nan") for m in metric_names}
            n_detections = 0
        rows.append({**params, **scores, "n_detections": n_detections})
    return pd.DataFrame(rows)


def rank_aggregate(
    df: pd.DataFrame,
    metric_names: list[str],
    *,
    param_cols: list[str],
    lower_is_better: set[str] | None = None,
) -> pd.DataFrame:
    """Aggregate ranks across metrics; lower mean_rank = better.

    Each metric is ranked independently (ties share the average rank). Metrics in
    ``lower_is_better`` rank ascending (rank 1 = smallest value); all others rank
    descending (rank 1 = largest value). A NaN metric value yields a NaN rank and
    is skipped by the mean, so a combo is scored only on the metrics it has. Rows
    are sorted best-first. Ties on ``mean_rank`` go to the smallest ``bias``,
    then the smallest ``threshold``, then the remaining ``param_cols`` in order,
    independent of the order ``param_cols`` is given in.
    """
    lower_is_better = lower_is_better or set()
    ranked = df.copy()
    for m in metric_names:
        ranked[f"rank_{m}"] = ranked[m].rank(
            ascending=(m in lower_is_better), method="average"
        )
    rank_cols = [f"rank_{m}" for m in metric_names]
    ranked["mean_rank"] = ranked[rank_cols].mean(axis=1)  # skipna=True by default
    tie_break = [c for c in _TIE_BREAK_ORDER if c in param_cols] + [
        c for c in param_cols if c not in _TIE_BREAK_ORDER
    ]
    return ranked.sort_values(["mean_rank", *tie_break]).reset_index(drop=True)


def best_params(
    ranked: pd.DataFrame, param_cols: list[str], metric_names: list[str]
) -> dict | None:
    """Pick the top combo from a ``rank_aggregate`` result.

    Returns the best-ranked row as ``{param/metric/rank -> value}``, or ``None``
    if ``mean_rank`` is NaN for every combo (no metric scored any combo).
    """
    if ranked.empty or ranked["mean_rank"].isna().all():
        return None
    top = ranked.iloc[0]  # rank_aggregate already sorted best-first
    return {
        **{c: top[c] for c in param_cols},
        "mean_rank": float(top["mean_rank"]),
        **{m: float(top[m]) for m in metric_names},
        **{f"rank_{m}": float(top[f"rank_{m}"]) for m in metric_names},
    }
