"""Tests for the thalamic bipolar montage module."""

import mne
import numpy as np
import pandas as pd
import pytest

from ei_onset.montage import (
    EmptyMontageError,
    apply_montage,
    build_montage,
    build_region_channel_map,
    load_bids_electrodes,
    montage_recording,
    normalize_channel_name,
    region_label,
    to_raw,
)

_BIDS_TSV = (
    "name\tx\ty\tz\tsize\tgroup\themisphere\ttype\tregion\n"
    "ATH1\tn/a\tn/a\tn/a\tn/a\tATH\tL\tdepth\tthal_ant\n"
    "ATH2\tn/a\tn/a\tn/a\tn/a\tATH\tL\tdepth\tthal_ant\n"
    "RJ1\tn/a\tn/a\tn/a\tn/a\tRJ\tn/a\tdepth\tthal_mid\n"
    "RJ2\tn/a\tn/a\tn/a\tn/a\tRJ\tn/a\tdepth\tthal_mid\n"
)


def test_load_bids_electrodes_maps_schema_and_patient_id(tmp_path):
    tsv = tmp_path / "sub-TST01_electrodes.tsv"
    tsv.write_text(_BIDS_TSV)

    df = load_bids_electrodes(tsv)

    assert list(df.columns) == ["patient_id", "channel_name", "region", "side"]
    assert (df["patient_id"] == "TST01").all()  # derived from filename
    assert df["channel_name"].tolist() == ["ATH1", "ATH2", "RJ1", "RJ2"]
    assert df["region"].tolist() == ["thal_ant", "thal_ant", "thal_mid", "thal_mid"]
    # "n/a" side passed through unchanged (no fallback).
    assert df["side"].tolist() == ["L", "L", "n/a", "n/a"]


def test_load_bids_electrodes_missing_required_column_raises(tmp_path):
    # Drop the 'region' column -> structural error, not a late KeyError.
    tsv = tmp_path / "sub-S1_electrodes.tsv"
    tsv.write_text("name\themisphere\nATH1\tL\nATH2\tL\n")
    with pytest.raises(ValueError, match="region"):
        load_bids_electrodes(tsv)


def test_montage_recording_empty_is_recoverable_error(tmp_path):
    # Well-formed TSV, but no contact matches the recording -> EmptyMontageError
    # (a ValueError subclass), which io.iter_seizures treats as warn-and-skip.
    tsv = tmp_path / "sub-S1_electrodes.tsv"
    tsv.write_text(_BIDS_TSV)
    info = mne.create_info(["XX1", "XX2"], sfreq=256.0, ch_types="eeg")
    raw = mne.io.RawArray(np.zeros((2, 512)), info, verbose="ERROR")
    with pytest.raises(EmptyMontageError):
        montage_recording(raw, tsv, region_prefix="thal")


def test_montage_recording_bad_schema_is_hard_error(tmp_path):
    # Structurally invalid TSV -> plain ValueError (not EmptyMontageError), so it
    # propagates as a hard error rather than being skipped.
    tsv = tmp_path / "sub-S1_electrodes.tsv"
    tsv.write_text("name\themisphere\nATH1\tL\n")
    info = mne.create_info(["ATH1"], sfreq=256.0, ch_types="eeg")
    raw = mne.io.RawArray(np.zeros((1, 512)), info, verbose="ERROR")
    with pytest.raises(ValueError) as excinfo:
        montage_recording(raw, tsv, region_prefix="thal")
    assert not isinstance(excinfo.value, EmptyMontageError)


def test_load_bids_electrodes_feeds_build_montage_with_na_side(tmp_path):
    tsv = tmp_path / "sub-TST01_electrodes.tsv"
    tsv.write_text(_BIDS_TSV)

    montage = build_montage(load_bids_electrodes(tsv))

    # "n/a" is a valid grouping value, so RJ1-RJ2 pairs without error.
    assert montage["bipolar_channel_name"].tolist() == ["ATH1-ATH2", "RJ1-RJ2"]
    assert montage.loc[montage["bipolar_channel_name"] == "RJ1-RJ2", "side"].iloc[0] == "n/a"


def test_normalize_channel_name():
    assert normalize_channel_name("POL A-TH1") == "ATH1"
    assert normalize_channel_name("POL M-TH2 ") == "MTH2"
    assert normalize_channel_name("ATH1") == "ATH1"  # idempotent


def test_build_montage_overlapping_pairs_within_shaft_and_side():
    mapping = pd.DataFrame(
        {
            "patient_id": ["P1"] * 4,
            "channel_name": ["ATH1", "ATH2", "ATH3", "PTH1"],  # PTH1 is solo
            "region": ["thal_ant", "thal_ant", "thal_ant", "thal_post"],
            "side": ["left", "left", "left", "left"],
        }
    )
    montage = build_montage(mapping)

    # ATH1-ATH2, ATH2-ATH3 (overlapping); PTH1 solo -> dropped.
    assert montage["bipolar_channel_name"].tolist() == ["ATH1-ATH2", "ATH2-ATH3"]
    assert (montage["region"] == "thal_ant").all()
    assert (montage["side"] == "left").all()


def test_build_montage_pairs_across_hemispheres():
    # One shaft (MTH) crossing the midline -> adjacent pairs form across sides.
    mapping = pd.DataFrame(
        {
            "patient_id": ["P1"] * 4,
            "channel_name": ["MTH1", "MTH2", "MTH3", "MTH4"],
            "region": ["thal_mid"] * 4,
            "side": ["L", "L", "R", "R"],
        }
    )
    montage = build_montage(mapping)

    assert montage["bipolar_channel_name"].tolist() == [
        "MTH1-MTH2", "MTH2-MTH3", "MTH3-MTH4",
    ]
    # MTH2-MTH3 is the cross-hemisphere pair (anode L, cathode R).
    cross = montage[montage["bipolar_channel_name"] == "MTH2-MTH3"].iloc[0]
    assert (cross["side_1"], cross["side_2"]) == ("L", "R")
    # Attribution is by the anode (first contact): MTH1-MTH2 -> L (MTH1 left),
    # MTH3-MTH4 -> R (MTH3 right); MTH2-MTH3 -> L (anode MTH2 left).
    cmap = build_region_channel_map(montage)
    assert cmap["L_thal_mid"] == ["MTH1-MTH2", "MTH2-MTH3"]
    assert cmap["R_thal_mid"] == ["MTH3-MTH4"]


def test_build_montage_blank_side_tolerated():
    # A blank/missing side is tolerated: that endpoint yields no region token,
    # so the channel is attributed only via its labeled end.
    mapping = pd.DataFrame(
        {
            "patient_id": ["P1", "P1"],
            "channel_name": ["ATH1", "ATH2"],
            "region": ["thal_ant", "thal_ant"],
            "side": ["L", None],
        }
    )
    montage = build_montage(mapping)  # no raise
    assert montage["bipolar_channel_name"].tolist() == ["ATH1-ATH2"]
    assert build_region_channel_map(montage) == {"L_thal_ant": ["ATH1-ATH2"]}


def _raw_from(ch_names, data):
    info = mne.create_info(list(ch_names), sfreq=100.0, ch_types="eeg")
    return mne.io.RawArray(np.asarray(data, dtype=float), info, verbose="ERROR")


def test_apply_montage_computes_anode_minus_cathode():
    rng = np.random.default_rng(0)
    raw_data = rng.standard_normal((3, 50))
    # Raw uses un-normalized labels to exercise normalization on apply.
    raw = _raw_from(["POL A-TH1", "POL A-TH2", "POL A-TH3"], raw_data)

    mapping = pd.DataFrame(
        {
            "patient_id": ["P1"] * 3,
            "channel_name": ["ATH1", "ATH2", "ATH3"],
            "region": ["thal_ant"] * 3,
            "side": ["left"] * 3,
        }
    )
    montage = build_montage(mapping)
    signals, names = apply_montage(raw, montage, patient_id="P1")

    assert names == ["ATH1-ATH2", "ATH2-ATH3"]
    assert signals.shape == (2, 50)
    np.testing.assert_allclose(signals[0], raw_data[0] - raw_data[1])
    np.testing.assert_allclose(signals[1], raw_data[1] - raw_data[2])


def test_apply_montage_drops_rows_with_absent_contact():
    raw = _raw_from(["POL A-TH1", "POL A-TH2"], np.zeros((2, 10)))
    # Montage references ATH3, which the recording does not contain.
    mapping = pd.DataFrame(
        {
            "patient_id": ["P1"] * 3,
            "channel_name": ["ATH1", "ATH2", "ATH3"],
            "region": ["thal_ant"] * 3,
            "side": ["left"] * 3,
        }
    )
    montage = build_montage(mapping)  # ATH1-ATH2, ATH2-ATH3
    signals, names = apply_montage(raw, montage)

    # ATH2-ATH3 dropped (ATH3 absent); only ATH1-ATH2 survives.
    assert names == ["ATH1-ATH2"]
    assert signals.shape == (1, 10)


def test_apply_montage_raises_on_duplicate_normalized_names():
    # "POL A-TH1" and "ATH1" both normalize to "ATH1" -> ambiguous lookup.
    raw = _raw_from(["POL A-TH1", "ATH1", "POL A-TH2"], np.zeros((3, 10)))
    mapping = pd.DataFrame(
        {
            "patient_id": ["P1"] * 2,
            "channel_name": ["ATH1", "ATH2"],
            "region": ["thal_ant"] * 2,
            "side": ["left"] * 2,
        }
    )
    montage = build_montage(mapping)
    with pytest.raises(ValueError, match="ambiguous"):
        apply_montage(raw, montage)


def test_region_label_combines_hemisphere_and_region():
    assert region_label("thal_ant", "L") == "L_thal_ant"
    assert region_label("thal_mid", "R") == "R_thal_mid"
    # n/a side and unknown region are dropped (no clinician token).
    assert region_label("thal_mid", "n/a") is None
    assert region_label("thal_unknown", "L") is None


def test_build_region_channel_map_groups_by_token_and_keeps_survivors():
    mapping = pd.DataFrame(
        {
            "patient_id": ["P1"] * 6,
            "channel_name": ["ATH1", "ATH2", "MTH1", "MTH2", "PTH1", "PTH2"],
            "region": ["thal_ant", "thal_ant", "thal_mid", "thal_mid",
                       "thal_post", "thal_post"],
            "side": ["L", "L", "R", "R", "L", "L"],
        }
    )
    montage = build_montage(mapping)  # ATH1-ATH2, MTH1-MTH2, PTH1-PTH2

    # PTH1-PTH2 absent from the recording -> excluded from the map.
    cmap = build_region_channel_map(montage, keep_names=["ATH1-ATH2", "MTH1-MTH2"])
    assert cmap == {
        "L_thal_ant": ["ATH1-ATH2"],
        "R_thal_mid": ["MTH1-MTH2"],
    }


def test_montage_recording_returns_derived_channel_map(tmp_path):
    tsv = tmp_path / "sub-S1_electrodes.tsv"
    tsv.write_text(_BIDS_TSV)  # ATH1/ATH2 (L thal_ant), RJ1/RJ2 (n/a thal_mid)
    raw = _raw_from(["ATH1", "ATH2", "RJ1", "RJ2"], np.zeros((4, 200)))

    montaged, cmap = montage_recording(raw, tsv, region_prefix="thal")

    assert montaged.ch_names == ["ATH1-ATH2", "RJ1-RJ2"]
    # RJ1-RJ2 has n/a side -> no token -> dropped from the map.
    assert cmap == {"L_thal_ant": ["ATH1-ATH2"]}


def test_to_raw_roundtrips_into_mne():
    signals = np.ones((2, 20))
    raw = to_raw(signals, ["ATH1-ATH2", "ATH2-ATH3"], sfreq=100.0)
    assert raw.ch_names == ["ATH1-ATH2", "ATH2-ATH3"]
    assert raw.get_data().shape == (2, 20)


# ── One-contact rule (seizure-transitions 2026-11-13 revision, A1) ────────────

def _one_contact_mapping():
    # Same cases as seizure-transitions tests/test_bipolar_label_rule.py, laid
    # out on shafts. "n/a" region = contact outside any region.
    return pd.DataFrame(
        [
            ("P1", "RAT1", "thal_ant", "R"), ("P1", "RAT2", "n/a", "n/a"),
            ("P1", "XA1", "n/a", "n/a"), ("P1", "XA2", "thal_mid", "L"),
            ("P1", "XX1", "n/a", "n/a"), ("P1", "XX2", "n/a", "n/a"),
            ("P1", "AM1", "thal_ant", "L"), ("P1", "AM2", "thal_mid", "R"),
            ("P1", "MA1", "thal_mid", "R"), ("P1", "MA2", "thal_ant", "L"),
            ("P1", "HT1", "hpc", "L"), ("P1", "HT2", "thal_post", "L"),
        ],
        columns=["patient_id", "channel_name", "region", "side"],
    )


@pytest.mark.parametrize("name, region, side", [
    ("RAT1-RAT2", "thal_ant", "R"),    # second contact unlabelled -> from the first
    ("XA1-XA2", "thal_mid", "L"),      # first contact unlabelled -> from the second
    ("AM1-AM2", "thal_ant", "L"),      # different regions/sides -> first contact wins
    ("MA1-MA2", "thal_mid", "R"),
    ("HT1-HT2", "thal_post", "L"),     # first contact outside the prefix -> thalamic one
])
def test_one_contact_rule_labels(name, region, side):
    montage = build_montage(_one_contact_mapping(), region_prefix="thal")
    row = montage.set_index("bipolar_channel_name").loc[name]
    assert (row["region"], row["side"]) == (region, side)


def test_one_contact_rule_drops_pairs_without_a_labelled_contact():
    montage = build_montage(_one_contact_mapping(), region_prefix="thal")
    assert "XX1-XX2" not in montage["bipolar_channel_name"].tolist()


def test_build_montage_never_pairs_across_a_numbering_gap():
    mapping = pd.DataFrame({
        "patient_id": ["P1"] * 3,
        "channel_name": ["LG1", "LG2", "LG4"],
        "region": ["thal_ant"] * 3,
        "side": ["L"] * 3,
    })
    assert build_montage(mapping)["bipolar_channel_name"].tolist() == ["LG1-LG2"]


def test_montage_recording_keeps_pair_with_one_thalamic_contact(tmp_path):
    # RAT2 is outside the thalamus: before the fix the region filter removed it
    # first, leaving RAT1 solo and dropping the channel. LG2 (cortex) used to be
    # filtered out too, wrongly pairing LG1-LG3.
    tsv = tmp_path / "sub-S1_electrodes.tsv"
    tsv.write_text(
        "name\themisphere\tregion\n"
        "RAT1\tR\tthal_ant\nRAT2\tn/a\tn/a\n"
        "LG1\tL\tthal_ant\nLG2\tL\tctx\nLG3\tL\tthal_mid\n"
    )
    names = ["RAT1", "RAT2", "LG1", "LG2", "LG3"]
    raw = _raw_from(names, np.zeros((5, 200)))

    montaged, cmap = montage_recording(raw, tsv, region_prefix="thal")

    assert montaged.ch_names == ["RAT1-RAT2", "LG1-LG2", "LG2-LG3"]
    assert cmap == {
        "R_thal_ant": ["RAT1-RAT2"],
        "L_thal_ant": ["LG1-LG2"],
        "L_thal_mid": ["LG2-LG3"],
    }
