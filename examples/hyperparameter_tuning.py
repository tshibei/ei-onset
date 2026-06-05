"""Grid-search detection parameters against ground truth for one seizure.

Tuning is the only workflow: sweep parameters, score against the clinician
metrics, and pick the best. This is the Python-API form of `ei-onset tune`.
"""

from pathlib import Path

from ei_onset import evaluation
from ei_onset import io as io_mod
from ei_onset.tuning import best_params, grid_search, rank_aggregate

DATA = Path("examples/tutorial_data")


def main():
    (raw, truth), = io_mod.iter_seizures(
        DATA / "tutorial_metadata.csv",
        DATA / "tutorial_channel_map.json",
        DATA,
        bids_root=DATA,
        region_prefix="thal",
    )
    metrics = evaluation.available()
    ranked = rank_aggregate(
        grid_search(
            raw, truth,
            param_grid={"threshold": [0.03, 0.1, 0.3, 1.0], "bias": [0.01]},
            metric_names=metrics,
            progress=False,
            start_sec=truth.seizure_onset_sec,
        ),
        metrics,
        param_cols=["threshold", "bias"],
    )
    print(ranked[["threshold", *metrics, "mean_rank"]].to_string(index=False))
    print("best:", best_params(ranked, ["threshold", "bias"], metrics))


if __name__ == "__main__":
    main()
