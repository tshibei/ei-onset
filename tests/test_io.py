"""Tests for ground-truth parsing and metric column requirements."""

from datetime import datetime, timezone

import pandas as pd

from ei_onset.evaluation import GroundTruth, required_metadata_columns


def test_ground_truth_from_row():
    row = pd.Series({
        "seizure_id": "sz_001",
        "patient_id": "P1",
        "recording_file": "p1_sz1.edf",
        "thalamic_order": "L_thal_ant;L_thal_post",
        "thalamic_onset_timing_s": 7.0,
        "seizure_start_date_time": "2024-01-01T00:00:04+00:00",
    })
    truth = GroundTruth.from_row(row, channel_map={"L_thal_ant": ["A1"]})
    assert truth.thalamic_order == [frozenset({"L_thal_ant"}), frozenset({"L_thal_post"})]
    # thalamic_onset is derived: the first rank of thalamic_order.
    assert truth.thalamic_onset == frozenset({"L_thal_ant"})
    assert truth.thalamic_onset_timing_s == 7.0
    assert truth.patient_id == "P1"
    assert truth.recording_file == "p1_sz1.edf"
    assert truth.seizure_start == datetime(2024, 1, 1, 0, 0, 4, tzinfo=timezone.utc)
    # is_md_involved is derived; no L_thal_mid/R_thal_mid in order -> False.
    assert truth.is_md_involved is False


def test_ground_truth_from_row_with_tie_group():
    row = pd.Series({
        "seizure_id": "sz_003",
        "thalamic_order": "L_thal_ant;L_thal_mid/R_thal_mid;L_thal_post",
        "thalamic_onset_timing_s": 5.0,
    })
    truth = GroundTruth.from_row(row)
    assert truth.thalamic_order == [
        frozenset({"L_thal_ant"}),
        frozenset({"L_thal_mid", "R_thal_mid"}),
        frozenset({"L_thal_post"}),
    ]
    assert truth.thalamic_onset == frozenset({"L_thal_ant"})
    # Derived from L_thal_mid/R_thal_mid presence in order.
    assert truth.is_md_involved is True


def test_thalamic_onset_derived_from_tied_first_group():
    row = pd.Series({
        "seizure_id": "sz_004",
        "thalamic_order": "L_thal_mid/R_thal_mid;L_thal_ant",
        "thalamic_onset_timing_s": 3.0,
    })
    truth = GroundTruth.from_row(row)
    assert truth.thalamic_onset == frozenset({"L_thal_mid", "R_thal_mid"})
    assert truth.is_md_involved is True


def test_is_md_involved_derived_from_lmd_only():
    """L_thal_mid alone (no R_thal_mid) still counts as MD involved."""
    row = pd.Series({
        "seizure_id": "sz_005",
        "thalamic_order": "L_thal_ant;L_thal_mid",
        "thalamic_onset_timing_s": 2.0,
    })
    assert GroundTruth.from_row(row).is_md_involved is True


def test_is_md_involved_derived_from_rmd_only():
    """R_thal_mid alone (no L_thal_mid) still counts as MD involved."""
    row = pd.Series({
        "seizure_id": "sz_006",
        "thalamic_order": "R_thal_ant;R_thal_mid",
        "thalamic_onset_timing_s": 2.0,
    })
    assert GroundTruth.from_row(row).is_md_involved is True


def test_ground_truth_from_events_row():
    # Onset comes from seizure_onset_s; patient_id/recording_file from the layout.
    row = pd.Series({
        "seizure_onset_s": 3804.0,
        "seizure_id": 2,
        "thalamic_order": "L_thal_post;L_thal_mid",
        "thalamic_onset_timing_s": 5.0,
        "det_thalamic_order": "L_thal_mid",  # extra column, ignored by GroundTruth
    })
    truth = GroundTruth.from_events_row(
        row, patient_id="S1", recording_file="/ext/sz2.edf",
        channel_map={"L_thal_mid": ["MTH1-MTH2"]},
    )
    assert truth.seizure_id == "2"
    assert truth.seizure_onset_sec == 3804.0
    assert truth.seizure_start is None
    assert truth.patient_id == "S1"
    assert truth.recording_file == "/ext/sz2.edf"
    assert truth.thalamic_order == [frozenset({"L_thal_post"}), frozenset({"L_thal_mid"})]
    assert truth.thalamic_onset_timing_s == 5.0
    assert truth.is_md_involved is True


def test_required_metadata_columns_mapping():
    assert required_metadata_columns(
        ["thalamic_order_pairwise_agreement"]
    ) == {"thalamic_order"}
    # The timing metric needs only the timing column.
    assert required_metadata_columns(
        ["thalamic_onset_timing_within5s"]
    ) == {"thalamic_onset_timing_s"}
    # Unknown (custom) metrics impose no column requirement.
    assert required_metadata_columns(["some_custom_metric"]) == set()
