"""Tests for the ei-onset CLI (`run` and `tune`)."""

import json

import mne
import numpy as np
import pandas as pd
from typer.testing import CliRunner

from ei_onset import io as io_mod
from ei_onset.cli import app

runner = CliRunner()

_ELECTRODES_TSV = (
    "name\tx\ty\tz\tsize\tgroup\themisphere\ttype\tregion\n"
    "ATH1\tn/a\tn/a\tn/a\tn/a\tATH\tL\tdepth\tthal_ant\n"
    "ATH2\tn/a\tn/a\tn/a\tn/a\tATH\tL\tdepth\tthal_ant\n"
    "ATH3\tn/a\tn/a\tn/a\tn/a\tATH\tL\tdepth\tthal_ant\n"
)


def _burst_data(n_ch, n, burst_rows, sfreq=256.0):
    """Noise with a 40 Hz (gamma) burst on the given rows, for ER detection."""
    rng = np.random.default_rng(0)
    data = rng.standard_normal((n_ch, n)) * 1e-5
    bs, bl = int(5 * sfreq), int(2 * sfreq)
    t = np.arange(bl) / sfreq
    for r in burst_rows:
        data[r, bs : bs + bl] += 5e-5 * np.sin(2 * np.pi * 40 * t)
    return data


def _write_raw(path, ch_names, data, sfreq=256.0):
    info = mne.create_info(list(ch_names), sfreq=sfreq, ch_types="eeg")
    raw = mne.io.RawArray(np.asarray(data, dtype=float), info, verbose="ERROR")
    raw.save(path, overwrite=True, verbose="ERROR")


def test_run_writes_ei_columns(tmp_path):
    rec = tmp_path / "rec_raw.fif"
    _write_raw(rec, ["A1", "B1", "C1"], _burst_data(3, 256 * 10, [0]))
    out = tmp_path / "onsets.csv"

    result = runner.invoke(app, ["run", str(rec), "-o", str(out), "--threshold", "5"])

    assert result.exit_code == 0, result.output
    df = pd.read_csv(out)
    assert list(df.columns) == [
        "channel", "onset_time", "alarm_time", "detection_value",
        "raw_ei", "normalized_ei", "ei_window_truncated",
    ]
    assert not df.empty


def test_run_with_electrodes_uses_bipolar_names(tmp_path):
    rec = tmp_path / "rec_raw.fif"
    # Burst on ATH1 only -> the bipolar ATH1-ATH2 carries it.
    _write_raw(rec, ["ATH1", "ATH2", "ATH3"], _burst_data(3, 256 * 10, [0]))
    tsv = tmp_path / "sub-S1_electrodes.tsv"
    tsv.write_text(_ELECTRODES_TSV)
    out = tmp_path / "onsets.csv"

    result = runner.invoke(
        app,
        ["run", str(rec), "-o", str(out), "--electrodes", str(tsv), "--threshold", "5"],
    )

    assert result.exit_code == 0, result.output
    df = pd.read_csv(out)
    assert not df.empty
    # Detection ran on the bipolar montage, not the raw monopolar channels.
    assert set(df["channel"]) <= {"ATH1-ATH2", "ATH2-ATH3"}


def test_run_electrodes_no_matching_region_errors(tmp_path):
    rec = tmp_path / "rec_raw.fif"
    _write_raw(rec, ["ATH1", "ATH2"], _burst_data(2, 256 * 10, [0]))
    tsv = tmp_path / "sub-S1_electrodes.tsv"
    tsv.write_text(_ELECTRODES_TSV)
    out = tmp_path / "onsets.csv"

    # No "hpc*" contacts -> empty montage -> hard error (exit != 0).
    result = runner.invoke(
        app,
        ["run", str(rec), "-o", str(out), "--electrodes", str(tsv),
         "--region-prefix", "hpc"],
    )

    assert result.exit_code != 0


def test_tune_with_bids_root(tmp_path):
    rec = tmp_path / "rec_raw.fif"
    _write_raw(rec, ["ATH1", "ATH2", "ATH3"], _burst_data(3, 256 * 10, [0]))

    bids = tmp_path / "bids"
    bids.mkdir()
    (bids / "sub-S1_electrodes.tsv").write_text(_ELECTRODES_TSV)

    meta = tmp_path / "meta.csv"
    pd.DataFrame(
        [{
            "seizure_id": "sz1", "patient_id": "S1", "recording_file": "rec_raw.fif",
            "thalamic_order": "", "thalamic_onset": "", "thalamic_onset_timing_s": "",
        }]
    ).to_csv(meta, index=False)

    cmap = tmp_path / "cmap.json"
    cmap.write_text(json.dumps({"S1": {}}))
    out = tmp_path / "tuning.csv"

    result = runner.invoke(
        app,
        ["tune", str(meta), "--channel-map", str(cmap),
         "--recordings-root", str(tmp_path), "--bids-root", str(bids),
         "--grid", "threshold=5,20", "--metric", "thalamic_onset_timing_within5s",
         "-o", str(out)],
    )

    assert result.exit_code == 0, result.output
    df = pd.read_csv(out)
    assert len(df) == 2  # one row per grid point
    assert "seizure_id" in df.columns


def test_tune_missing_electrodes_skips_seizure(tmp_path):
    rec = tmp_path / "rec_raw.fif"
    _write_raw(rec, ["ATH1", "ATH2"], _burst_data(2, 256 * 10, [0]))

    bids = tmp_path / "bids"
    bids.mkdir()  # empty: no sub-S1_electrodes.tsv

    meta = tmp_path / "meta.csv"
    pd.DataFrame(
        [{
            "seizure_id": "sz1", "patient_id": "S1", "recording_file": "rec_raw.fif",
            "thalamic_order": "", "thalamic_onset": "", "thalamic_onset_timing_s": "",
        }]
    ).to_csv(meta, index=False)

    cmap = tmp_path / "cmap.json"
    cmap.write_text(json.dumps({"S1": {}}))
    out = tmp_path / "tuning.csv"

    result = runner.invoke(
        app,
        ["tune", str(meta), "--channel-map", str(cmap),
         "--recordings-root", str(tmp_path), "--bids-root", str(bids),
         "--grid", "threshold=5", "--metric", "thalamic_onset_timing_within5s",
         "-o", str(out)],
    )

    # All seizures skipped -> no rows to concat -> command fails loudly.
    assert result.exit_code != 0


def test_tune_writes_ranked_and_best_params(tmp_path):
    rec = tmp_path / "rec_raw.fif"
    _write_raw(rec, ["ATH1", "ATH2", "ATH3"], _burst_data(3, 256 * 10, [0]))

    bids = tmp_path / "bids"
    bids.mkdir()
    (bids / "sub-S1_electrodes.tsv").write_text(_ELECTRODES_TSV)

    meta = tmp_path / "meta.csv"
    pd.DataFrame(
        [{
            "seizure_id": "sz1", "patient_id": "S1", "recording_file": "rec_raw.fif",
            "thalamic_order": "", "thalamic_onset": "", "thalamic_onset_timing_s": "",
        }]
    ).to_csv(meta, index=False)

    cmap = tmp_path / "cmap.json"
    cmap.write_text(json.dumps({"S1": {}}))
    out = tmp_path / "tuning.csv"

    result = runner.invoke(
        app,
        ["tune", str(meta), "--channel-map", str(cmap),
         "--recordings-root", str(tmp_path), "--bids-root", str(bids),
         "--grid", "threshold=5,20", "--metric", "md_involvement_accuracy",
         "-o", str(out)],
    )

    assert result.exit_code == 0, result.output
    df = pd.read_csv(out)
    assert len(df) == 2  # one row per grid point
    assert {"seizure_id", "mean_rank", "rank_md_involvement_accuracy"} <= set(df.columns)

    best_path = tmp_path / "best_params.csv"
    assert best_path.exists()
    best = pd.read_csv(best_path)
    assert len(best) == 1  # one best row per seizure
    assert list(best["seizure_id"]) == ["sz1"]
    assert "threshold" in best.columns


def _write_meta(path, rows):
    pd.DataFrame(
        [
            {
                "seizure_id": sz, "patient_id": pid, "recording_file": "rec_raw.fif",
                "thalamic_order": "", "thalamic_onset": "",
                "thalamic_onset_timing_s": "",
            }
            for sz, pid in rows
        ]
    ).to_csv(path, index=False)


def test_iter_seizures_bids_root_yields_bipolar(tmp_path):
    rec = tmp_path / "rec_raw.fif"
    _write_raw(rec, ["ATH1", "ATH2", "ATH3"], _burst_data(3, 256 * 10, [0]))
    bids = tmp_path / "bids"
    bids.mkdir()
    (bids / "sub-S1_electrodes.tsv").write_text(_ELECTRODES_TSV)
    meta = tmp_path / "meta.csv"
    _write_meta(meta, [("sz1", "S1")])
    cmap = tmp_path / "cmap.json"
    cmap.write_text(json.dumps({"S1": {}}))

    pairs = list(io_mod.iter_seizures(meta, cmap, tmp_path, bids_root=bids))

    assert len(pairs) == 1
    raw, truth = pairs[0]
    # The cohort path applied the bipolar montage: channels are bipolar names.
    assert raw.ch_names == ["ATH1-ATH2", "ATH2-ATH3"]
    assert truth.seizure_id == "sz1"


def test_tune_mixed_skip(tmp_path):
    rec = tmp_path / "rec_raw.fif"
    _write_raw(rec, ["ATH1", "ATH2", "ATH3"], _burst_data(3, 256 * 10, [0]))
    bids = tmp_path / "bids"
    bids.mkdir()
    (bids / "sub-S1_electrodes.tsv").write_text(_ELECTRODES_TSV)  # S1 only; S2 absent

    meta = tmp_path / "meta.csv"
    _write_meta(meta, [("sz1", "S1"), ("sz2", "S2")])
    cmap = tmp_path / "cmap.json"
    cmap.write_text(json.dumps({"S1": {}, "S2": {}}))
    out = tmp_path / "tuning.csv"

    result = runner.invoke(
        app,
        ["tune", str(meta), "--channel-map", str(cmap),
         "--recordings-root", str(tmp_path), "--bids-root", str(bids),
         "--grid", "threshold=5,20", "--metric", "thalamic_onset_timing_within5s",
         "-o", str(out)],
    )

    assert result.exit_code == 0, result.output
    df = pd.read_csv(out)
    # S2 skipped (no electrodes); only S1's two grid rows are written.
    assert set(df["seizure_id"]) == {"sz1"}
    assert len(df) == 2


def test_run_channels_ignored_warns_with_electrodes(tmp_path):
    rec = tmp_path / "rec_raw.fif"
    _write_raw(rec, ["ATH1", "ATH2", "ATH3"], _burst_data(3, 256 * 10, [0]))
    tsv = tmp_path / "sub-S1_electrodes.tsv"
    tsv.write_text(_ELECTRODES_TSV)
    out = tmp_path / "onsets.csv"

    result = runner.invoke(
        app,
        ["run", str(rec), "-o", str(out), "--electrodes", str(tsv),
         "--channels", "ATH1", "--threshold", "5"],
    )

    assert result.exit_code == 0, result.output
    assert "--channels is ignored" in result.output
