"""Tests for the ei-onset CLI (`tune`)."""

import json
from datetime import datetime, timezone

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

# Recording start; metadata sets seizure onset to +2 s (before the 5 s burst).
_MEAS_DATE = datetime(2024, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
_SEIZURE_START = "2024-01-01T00:00:02+00:00"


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
    raw.set_meas_date(_MEAS_DATE)
    raw.save(path, overwrite=True, verbose="ERROR")


def _write_meta(path, rows, thalamic_order=""):
    pd.DataFrame(
        [
            {
                "seizure_id": sz, "patient_id": pid, "recording_file": "rec_raw.fif",
                "thalamic_order": thalamic_order, "thalamic_onset_timing_s": "",
                "seizure_start_date_time": _SEIZURE_START,
            }
            for sz, pid in rows
        ]
    ).to_csv(path, index=False)


def _setup(tmp_path, rows=(("sz1", "S1"),)):
    _write_raw(tmp_path / "rec_raw.fif", ["ATH1", "ATH2", "ATH3"],
               _burst_data(3, 256 * 10, [0]))
    bids = tmp_path / "bids"
    bids.mkdir()
    (bids / "sub-S1_electrodes.tsv").write_text(_ELECTRODES_TSV)
    meta = tmp_path / "meta.csv"
    _write_meta(meta, rows)
    cmap = tmp_path / "cmap.json"
    cmap.write_text(json.dumps({pid: {} for _, pid in rows}))
    return meta, cmap, bids


def test_tune_writes_grid_best_and_detections(tmp_path):
    meta, cmap, bids = _setup(tmp_path)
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
    assert {"patient_id", "seizure_id", "mean_rank",
            "rank_md_involvement_accuracy"} <= set(df.columns)

    best = pd.read_csv(tmp_path / "best_params.csv")
    assert len(best) == 1
    assert list(best["seizure_id"]) == ["sz1"]
    assert "threshold" in best.columns

    det = pd.read_csv(tmp_path / "detections.csv")
    assert {"patient_id", "seizure_id", "recording_file", "channel",
            "onset_time", "raw_ei", "normalized_ei",
            "ei_window_truncated"} <= set(det.columns)
    assert (det["patient_id"] == "S1").all()
    assert not det.empty


def test_tune_plot_and_diagnostic(tmp_path):
    meta, cmap, bids = _setup(tmp_path)
    out = tmp_path / "tuning.csv"

    result = runner.invoke(
        app,
        ["tune", str(meta), "--channel-map", str(cmap),
         "--recordings-root", str(tmp_path), "--bids-root", str(bids),
         "--grid", "threshold=5,20", "--grid", "bias=0.1",
         "--metric", "md_involvement_accuracy", "-o", str(out),
         "--plot", "--grid-diagnostic"],
    )

    assert result.exit_code == 0, result.output
    assert (tmp_path / "onsets_S1_sz1.png").exists()
    assert (tmp_path / "cusum_S1_sz1.png").exists()


def test_tune_missing_electrodes_skips_all_errors(tmp_path):
    _write_raw(tmp_path / "rec_raw.fif", ["ATH1", "ATH2"],
               _burst_data(2, 256 * 10, [0]))
    bids = tmp_path / "bids"
    bids.mkdir()  # empty: no electrodes
    meta = tmp_path / "meta.csv"
    _write_meta(meta, [("sz1", "S1")])
    cmap = tmp_path / "cmap.json"
    cmap.write_text(json.dumps({"S1": {}}))

    result = runner.invoke(
        app,
        ["tune", str(meta), "--channel-map", str(cmap),
         "--recordings-root", str(tmp_path), "--bids-root", str(bids),
         "--grid", "threshold=5", "--metric", "md_involvement_accuracy",
         "-o", str(tmp_path / "tuning.csv")],
    )

    # All seizures skipped -> no grid rows -> command fails loudly.
    assert result.exit_code != 0


def test_iter_seizures_bids_root_yields_bipolar_with_onset(tmp_path):
    meta, cmap, bids = _setup(tmp_path)
    pairs = list(io_mod.iter_seizures(meta, cmap, tmp_path, bids_root=bids))

    assert len(pairs) == 1
    raw, truth = pairs[0]
    assert raw.ch_names == ["ATH1-ATH2", "ATH2-ATH3"]
    assert truth.seizure_id == "sz1"
    assert truth.seizure_onset_sec == 2.0  # seizure_start - meas_date


def test_tune_mixed_skip(tmp_path):
    _write_raw(tmp_path / "rec_raw.fif", ["ATH1", "ATH2", "ATH3"],
               _burst_data(3, 256 * 10, [0]))
    bids = tmp_path / "bids"
    bids.mkdir()
    (bids / "sub-S1_electrodes.tsv").write_text(_ELECTRODES_TSV)  # S1 only

    meta = tmp_path / "meta.csv"
    _write_meta(meta, [("sz1", "S1"), ("sz2", "S2")])
    cmap = tmp_path / "cmap.json"
    cmap.write_text(json.dumps({"S1": {}, "S2": {}}))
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
    assert set(df["seizure_id"]) == {"sz1"}  # S2 skipped (no electrodes)
    assert len(df) == 2
