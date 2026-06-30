"""Tests for the ei-onset CLI (`tune`) over a BIDS dataset."""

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

_MEAS_DATE = datetime(2024, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
# events.tsv records the onset directly, in seconds (before the 5 s burst).
_ONSET_S = 2.0


def _burst_data(n_ch, n, burst_rows, sfreq=256.0):
    """Noise with a 40 Hz (gamma) burst on the given rows, for ER detection."""
    rng = np.random.default_rng(0)
    data = rng.standard_normal((n_ch, n)) * 1e-5
    bs, bl = int(5 * sfreq), int(2 * sfreq)
    t = np.arange(bl) / sfreq
    for r in burst_rows:
        data[r, bs : bs + bl] += 5e-5 * np.sin(2 * np.pi * 40 * t)
    return data


def _write_edf(path, ch_names, data, sfreq=256.0):
    info = mne.create_info(list(ch_names), sfreq=sfreq, ch_types="eeg")
    raw = mne.io.RawArray(np.asarray(data, dtype=float), info, verbose="ERROR")
    raw.set_meas_date(_MEAS_DATE)
    raw.export(path, fmt="edf", overwrite=True, verbose="ERROR")


def _write_events(path, seizure_id, *, onset_s=_ONSET_S, thalamic_order=""):
    pd.DataFrame(
        [{
            "seizure_onset_s": onset_s, "seizure_id": seizure_id,
            "thalamic_order": thalamic_order, "thalamic_onset_timing_s": "",
        }],
        columns=["seizure_onset_s", "seizure_id", "thalamic_order",
                 "thalamic_onset_timing_s"],
    ).to_csv(path, sep="\t", index=False)


def _write_patient(
    dataset, pid, ch_names, data, *,
    seizure_id=1, thalamic_order="", electrodes=_ELECTRODES_TSV, recording=True,
):
    """Write one BIDS patient (electrodes + recording + events) under dataset."""
    ieeg = dataset / f"sub-{pid}" / "ieeg"
    ieeg.mkdir(parents=True, exist_ok=True)
    if electrodes is not None:
        (ieeg / f"sub-{pid}_electrodes.tsv").write_text(electrodes)
    if recording:
        _write_edf(ieeg / f"sub-{pid}_recording-01_ieeg.edf", ch_names, data)
    _write_events(
        ieeg / f"sub-{pid}_recording-01_events.tsv", seizure_id,
        thalamic_order=thalamic_order,
    )


def _dataset(tmp_path):
    """A one-patient BIDS dataset; returns the dataset dir."""
    ds = tmp_path / "ds"
    _write_patient(ds, "S1", ["ATH1", "ATH2", "ATH3"], _burst_data(3, 256 * 10, [0]))
    return ds


def test_tune_writes_grid_best_and_detections(tmp_path):
    ds = _dataset(tmp_path)
    results = ds / "results"

    result = runner.invoke(
        app,
        ["tune", str(ds),
         "--grid", "threshold=5,20", "--metric", "md_involvement_accuracy"],
    )

    assert result.exit_code == 0, result.output
    df = pd.read_csv(results / "tuning.csv")
    assert len(df) == 2  # one row per grid point
    assert {"patient_id", "seizure_id", "mean_rank",
            "rank_md_involvement_accuracy"} <= set(df.columns)

    best = pd.read_csv(results / "best_params.csv")
    assert len(best) == 1
    assert "threshold" in best.columns

    det = pd.read_csv(results / "onsets.csv")
    assert {"patient_id", "seizure_id", "recording_file", "channel",
            "onset_time", "raw_ei", "normalized_ei",
            "ei_window_truncated"} <= set(det.columns)
    assert (det["patient_id"] == "S1").all()
    assert not det.empty

    order = pd.read_csv(results / "order.csv")
    assert {"patient_id", "seizure_id", "seizure_onset_s", "order",
            "onset_timing_s", "thalamic_order",
            "thalamic_onset_timing_s"} <= set(order.columns)
    assert (order["patient_id"] == "S1").all()
    assert len(order) == 1
    assert (order["seizure_onset_s"] == _ONSET_S).all()


def test_tune_uses_default_grid(tmp_path):
    # No --grid passed: the default sweeps threshold and bias over six values
    # each, so the full grid has 6 * 6 = 36 combinations per seizure.
    ds = _dataset(tmp_path)
    results = ds / "results"

    result = runner.invoke(
        app,
        ["tune", str(ds), "--metric", "md_involvement_accuracy"],
    )

    assert result.exit_code == 0, result.output
    df = pd.read_csv(results / "tuning.csv")
    assert len(df) == 36  # one row per default grid point
    assert set(df["threshold"]) == {0.03, 0.1, 0.3, 1.0, 3.0, 10.0}
    assert set(df["bias"]) == {0.003, 0.01, 0.03, 0.1, 0.3, 1.0}


def test_order_csv_ranks_regions_by_onset(tmp_path):
    # Two L-side thalamic regions; ATH (anterior) bursts at 5 s, PTH (posterior)
    # at 8 s, so the channel map derived from the montage orders L_thal_ant
    # before L_thal_post.
    sfreq = 256.0
    n = int(sfreq * 12)
    rng = np.random.default_rng(0)
    data = rng.standard_normal((4, n)) * 1e-5
    bl = int(2 * sfreq)
    t = np.arange(bl) / sfreq
    data[0, int(5 * sfreq):int(5 * sfreq) + bl] += 5e-5 * np.sin(2 * np.pi * 40 * t)
    data[2, int(8 * sfreq):int(8 * sfreq) + bl] += 5e-5 * np.sin(2 * np.pi * 40 * t)

    ds = tmp_path / "ds"
    electrodes = (
        "name\tx\ty\tz\tsize\tgroup\themisphere\ttype\tregion\n"
        "ATH1\tn/a\tn/a\tn/a\tn/a\tATH\tL\tdepth\tthal_ant\n"
        "ATH2\tn/a\tn/a\tn/a\tn/a\tATH\tL\tdepth\tthal_ant\n"
        "PTH1\tn/a\tn/a\tn/a\tn/a\tPTH\tL\tdepth\tthal_post\n"
        "PTH2\tn/a\tn/a\tn/a\tn/a\tPTH\tL\tdepth\tthal_post\n"
    )
    _write_patient(
        ds, "S1", ["ATH1", "ATH2", "PTH1", "PTH2"], data,
        electrodes=electrodes, thalamic_order="L_thal_ant;L_thal_post",
    )

    result = runner.invoke(
        app,
        ["tune", str(ds),
         "--grid", "threshold=5,20", "--metric", "thalamic_order_pairwise_agreement"],
    )

    assert result.exit_code == 0, result.output
    order = pd.read_csv(ds / "results" / "order.csv")
    assert len(order) == 1
    row = order.iloc[0]
    # Region tokens are derived from the montage (hemisphere + BIDS region). Both
    # L-side regions are recruited; their exact rank/tie structure depends on the
    # detector timing (region_order's ranking is unit-tested in test_evaluation).
    regions = {r for grp in row["order"].split(";") for r in grp.split("/")}
    assert regions == {"L_thal_ant", "L_thal_post"}
    assert row["thalamic_order"] == row["order"]
    # Onset latency is from the 2 s seizure onset; detection only searches
    # at/after the onset, so the latency is non-negative.
    assert row["onset_timing_s"] == row["thalamic_onset_timing_s"]
    assert row["onset_timing_s"] >= 0


def test_tune_plot_writes_summary(tmp_path):
    # --plot is a boolean flag: it writes the single summary figure, nothing
    # else. The CUSUM diagnostic is produced only by --grid-diagnostic.
    ds = _dataset(tmp_path)
    figures = ds / "results" / "figures"

    result = runner.invoke(
        app,
        ["tune", str(ds),
         "--grid", "threshold=5,20", "--grid", "bias=0.1",
         "--metric", "md_involvement_accuracy",
         "--plot"],
    )

    assert result.exit_code == 0, result.output
    assert (figures / "summary_S1_1.png").exists()
    assert not (figures / "grid_diagnostic_S1_1.png").exists()


def test_tune_plot_and_grid_diagnostic(tmp_path):
    # --plot and --grid-diagnostic are independent flags writing two figures.
    ds = _dataset(tmp_path)
    figures = ds / "results" / "figures"

    result = runner.invoke(
        app,
        ["tune", str(ds),
         "--grid", "threshold=5,20", "--grid", "bias=0.1",
         "--metric", "md_involvement_accuracy",
         "--plot", "--grid-diagnostic"],
    )

    assert result.exit_code == 0, result.output
    for prefix in ("summary", "grid_diagnostic"):
        assert (figures / f"{prefix}_S1_1.png").exists(), prefix


def test_tune_missing_electrodes_skips_all_errors(tmp_path):
    # Recording + events present, but no electrodes.tsv -> seizure skipped.
    ds = tmp_path / "ds"
    _write_patient(
        ds, "S1", ["ATH1", "ATH2", "ATH3"], _burst_data(3, 256 * 10, [0]),
        electrodes=None,
    )

    result = runner.invoke(
        app,
        ["tune", str(ds),
         "--grid", "threshold=5", "--metric", "md_involvement_accuracy"],
    )

    # All seizures skipped -> no grid rows -> command fails loudly.
    assert result.exit_code != 0


def test_iter_seizures_yields_bipolar_with_onset(tmp_path):
    ds = _dataset(tmp_path)
    pairs = list(io_mod.iter_seizures(ds))

    assert len(pairs) == 1
    raw, truth = pairs[0]
    assert raw.ch_names == ["ATH1-ATH2", "ATH2-ATH3"]
    assert truth.seizure_id == "1"
    assert truth.seizure_onset_sec == _ONSET_S  # straight from events.tsv
    # Channel map is derived from the montage: both ATH pairs are L thal_ant.
    assert truth.channel_map == {"L_thal_ant": ["ATH1-ATH2", "ATH2-ATH3"]}


def test_tune_subject_filter(tmp_path):
    # Two complete patients; --subject restricts the run to one of them.
    ds = tmp_path / "ds"
    _write_patient(ds, "S1", ["ATH1", "ATH2", "ATH3"],
                   _burst_data(3, 256 * 10, [0]), seizure_id=1)
    _write_patient(ds, "S2", ["ATH1", "ATH2", "ATH3"],
                   _burst_data(3, 256 * 10, [0]), seizure_id=2)

    result = runner.invoke(
        app,
        ["tune", str(ds), "--subject", "sub-S1",
         "--grid", "threshold=5,20", "--metric", "md_involvement_accuracy"],
    )

    assert result.exit_code == 0, result.output
    df = pd.read_csv(ds / "results" / "tuning.csv")
    assert set(df["patient_id"]) == {"S1"}


def test_tune_subject_filter_bare_id_and_comma_list(tmp_path):
    ds = tmp_path / "ds"
    for pid, sid in (("S1", 1), ("S2", 2), ("S3", 3)):
        _write_patient(ds, pid, ["ATH1", "ATH2", "ATH3"],
                       _burst_data(3, 256 * 10, [0]), seizure_id=sid)

    # Bare ids, comma-separated, plus an unknown subject (warned + skipped).
    result = runner.invoke(
        app,
        ["tune", str(ds), "--subject", "S1,S3,nope",
         "--grid", "threshold=5", "--metric", "md_involvement_accuracy"],
    )

    assert result.exit_code == 0, result.output
    df = pd.read_csv(ds / "results" / "tuning.csv")
    assert set(df["patient_id"]) == {"S1", "S3"}


def test_tune_mixed_skip(tmp_path):
    # S1 complete; S2 has events + recording but no electrodes -> skipped.
    ds = tmp_path / "ds"
    _write_patient(ds, "S1", ["ATH1", "ATH2", "ATH3"],
                   _burst_data(3, 256 * 10, [0]), seizure_id=1)
    _write_patient(ds, "S2", ["ATH1", "ATH2", "ATH3"],
                   _burst_data(3, 256 * 10, [0]), seizure_id=2, electrodes=None)

    result = runner.invoke(
        app,
        ["tune", str(ds),
         "--grid", "threshold=5,20", "--metric", "md_involvement_accuracy"],
    )

    assert result.exit_code == 0, result.output
    df = pd.read_csv(ds / "results" / "tuning.csv")
    assert set(df["seizure_id"]) == {1}  # S2 skipped (no electrodes)
    assert len(df) == 2
