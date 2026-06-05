"""Tests for metadata loading."""

from datetime import datetime, timezone

import pandas as pd
import pytest

from ei_onset import io as io_mod
from ei_onset.evaluation import GroundTruth, required_metadata_columns

_CORE_CSV = (
    "seizure_id,patient_id,recording_file,seizure_start_date_time\n"
    "sz1,P1,p1.edf,2024-01-01T00:00:04+00:00\n"
)


def test_ground_truth_from_row():
    row = pd.Series({
        "seizure_id": "sz_001",
        "patient_id": "P1",
        "recording_file": "p1_sz1.edf",
        "thalamic_order": "LANT;LPLV",
        "thalamic_onset_timing_s": 7.0,
        "seizure_start_date_time": "2024-01-01T00:00:04+00:00",
    })
    truth = GroundTruth.from_row(row, channel_map={"LANT": ["A1"]})
    assert truth.thalamic_order == [frozenset({"LANT"}), frozenset({"LPLV"})]
    # thalamic_onset is derived: the first rank of thalamic_order.
    assert truth.thalamic_onset == frozenset({"LANT"})
    assert truth.thalamic_onset_timing_s == 7.0
    assert truth.patient_id == "P1"
    assert truth.recording_file == "p1_sz1.edf"
    assert truth.seizure_start == datetime(2024, 1, 1, 0, 0, 4, tzinfo=timezone.utc)
    # is_md_involved is derived; no LMD/RMD in order -> False.
    assert truth.is_md_involved is False


def test_ground_truth_from_row_with_tie_group():
    row = pd.Series({
        "seizure_id": "sz_003",
        "thalamic_order": "LANT;LMD/RMD;LPLV",
        "thalamic_onset_timing_s": 5.0,
    })
    truth = GroundTruth.from_row(row)
    assert truth.thalamic_order == [
        frozenset({"LANT"}),
        frozenset({"LMD", "RMD"}),
        frozenset({"LPLV"}),
    ]
    assert truth.thalamic_onset == frozenset({"LANT"})
    # Derived from LMD/RMD presence in order.
    assert truth.is_md_involved is True


def test_thalamic_onset_derived_from_tied_first_group():
    row = pd.Series({
        "seizure_id": "sz_004",
        "thalamic_order": "LMD/RMD;LANT",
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
        "thalamic_onset_timing_s": 2.0,
    })
    assert GroundTruth.from_row(row).is_md_involved is True


def test_is_md_involved_derived_from_rmd_only():
    """RMD alone (no LMD) still counts as MD involved."""
    row = pd.Series({
        "seizure_id": "sz_006",
        "thalamic_order": "RANT;RMD",
        "thalamic_onset_timing_s": 2.0,
    })
    assert GroundTruth.from_row(row).is_md_involved is True


def test_load_metadata_missing_core_column_raises(tmp_path):
    csv = tmp_path / "meta.csv"
    csv.write_text("seizure_id,patient_id,recording_file\nsz1,P1,p1.edf\n")
    with pytest.raises(ValueError, match="seizure_start_date_time"):
        io_mod.load_metadata(csv)


def test_load_metadata_core_only_ok_without_metrics(tmp_path):
    # No thalamic_order / timing column, but those metrics aren't requested.
    csv = tmp_path / "meta.csv"
    csv.write_text(_CORE_CSV)
    df = io_mod.load_metadata(csv)
    assert list(df["seizure_id"]) == ["sz1"]


def test_load_metadata_requires_thalamic_order_for_order_metric(tmp_path):
    csv = tmp_path / "meta.csv"
    csv.write_text(_CORE_CSV)
    with pytest.raises(ValueError, match="thalamic_order"):
        io_mod.load_metadata(csv, ["thalamic_order_pairwise_agreement"])


def test_load_metadata_requires_timing_col_for_timing_metric(tmp_path):
    csv = tmp_path / "meta.csv"
    csv.write_text(_CORE_CSV)
    with pytest.raises(ValueError, match="thalamic_onset_timing_s"):
        io_mod.load_metadata(csv, ["thalamic_onset_timing_within5s"])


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


def test_load_channel_map_bad_json_raises(tmp_path):
    bad = tmp_path / "map.json"
    bad.write_text("{not valid json")
    with pytest.raises(ValueError, match="not valid JSON"):
        io_mod.load_channel_map(bad)


def test_load_channel_map_non_object_raises(tmp_path):
    arr = tmp_path / "map.json"
    arr.write_text("[1, 2, 3]")
    with pytest.raises(ValueError, match="must be a JSON object"):
        io_mod.load_channel_map(arr)
