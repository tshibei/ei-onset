"""Tests for metadata loading."""

import pandas as pd

from ei_onset.evaluation import GroundTruth


def test_ground_truth_from_row():
    row = pd.Series({
        "seizure_id": "sz_001",
        "thalamic_order": "LANT;LPLV",
        "thalamic_onset": "LANT",
        "thalamic_onset_timing_s": 7.0,
    })
    truth = GroundTruth.from_row(row, channel_map={"LANT": ["A1"]})
    assert truth.thalamic_order == [frozenset({"LANT"}), frozenset({"LPLV"})]
    assert truth.thalamic_onset == "LANT"
    assert truth.thalamic_onset_timing_s == 7.0
    # is_md_involved is now derived; no LMD/RMD in order -> False.
    assert truth.is_md_involved is False


def test_ground_truth_from_row_with_tie_group():
    row = pd.Series({
        "seizure_id": "sz_003",
        "thalamic_order": "LANT;LMD/RMD;LPLV",
        "thalamic_onset": "LANT",
        "thalamic_onset_timing_s": 5.0,
    })
    truth = GroundTruth.from_row(row)
    assert truth.thalamic_order == [
        frozenset({"LANT"}),
        frozenset({"LMD", "RMD"}),
        frozenset({"LPLV"}),
    ]
    assert truth.thalamic_onset == "LANT"
    # Derived from LMD/RMD presence in order.
    assert truth.is_md_involved is True


def test_ground_truth_from_row_with_tied_thalamic_onset():
    row = pd.Series({
        "seizure_id": "sz_004",
        "thalamic_order": "LMD/RMD;LANT",
        "thalamic_onset": "LMD/RMD",
        "thalamic_onset_timing_s": 3.0,
    })
    truth = GroundTruth.from_row(row)
    assert truth.thalamic_onset == frozenset({"LMD", "RMD"})
    assert truth.is_md_involved is True


def test_is_md_involved_derived_from_lmd_only():
    """LMD alone (no RMD) still counts as MD involved."""
    row = pd.Series({
        "seizure_id": "sz_005",
        "thalamic_order": "LANT;LMD",
        "thalamic_onset": "LANT",
        "thalamic_onset_timing_s": 2.0,
    })
    assert GroundTruth.from_row(row).is_md_involved is True


def test_is_md_involved_derived_from_rmd_only():
    """RMD alone (no LMD) still counts as MD involved."""
    row = pd.Series({
        "seizure_id": "sz_006",
        "thalamic_order": "RANT;RMD",
        "thalamic_onset": "RANT",
        "thalamic_onset_timing_s": 2.0,
    })
    assert GroundTruth.from_row(row).is_md_involved is True
