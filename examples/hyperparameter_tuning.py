"""Grid-search detection parameters against ground truth for one seizure."""

from ei_onset import GroundTruth, grid_search, load_recording


def main():
    raw = load_recording("examples/data/sample.edf")
    truth = GroundTruth(
        seizure_id="sz_001",
        thalamic_order=[frozenset({"LANT"}), frozenset({"LPLV"})],
        thalamic_onset="LANT",
        thalamic_onset_timing_s=7.0,
        channel_map={
            "LANT": ["A1"],
            "LPLV": ["B1"],
            "LMD": ["C1"],
            "RMD": ["D1"],
        },
    )
    df = grid_search(
        raw, truth,
        param_grid={"threshold": [10.0, 20.0, 30.0], "bias": [0.05, 0.1, 0.2]},
        metric_names=[
            "thalamic_order_pairwise_agreement",
            "thalamic_onset_timing_within5s",
            "md_order_agreement",
        ],
        primary_metric="thalamic_onset_timing_within5s",
    )
    print(df.head())


if __name__ == "__main__":
    main()
