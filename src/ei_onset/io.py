"""I/O for cohort-level metadata: per-seizure annotations and channel maps."""

import json
from collections.abc import Iterator
from pathlib import Path

import mne
import pandas as pd

from . import evaluation
from . import montage as montage_mod
from .bartolomei import load_recording
from .evaluation import GroundTruth

# Always required, independent of which metrics run.
CORE_METADATA_COLUMNS = (
    "seizure_id",
    "patient_id",
    "recording_file",
    "seizure_start_date_time",
)


def load_channel_map(path: Path) -> dict[str, dict[str, list[str]]]:
    """Load a JSON file mapping patient_id -> {anatomy -> [contact, ...]}."""
    try:
        with open(path) as f:
            data = json.load(f)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Channel map {path} is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(
            f"Channel map {path} must be a JSON object "
            f"{{patient_id: {{anatomy: [contacts]}}}}, got {type(data).__name__}."
        )
    return data


def load_metadata(
    path: Path, metric_names: list[str] | None = None
) -> pd.DataFrame:
    """Load and validate the per-seizure metadata CSV.

    The core columns are always required. If ``metric_names`` is given, columns
    those metrics depend on are required too (e.g. ``thalamic_order`` for the
    order/involvement metrics, ``thalamic_onset_timing_s`` for the timing metric).
    """
    df = pd.read_csv(path)
    required = list(CORE_METADATA_COLUMNS)
    if metric_names:
        required += sorted(evaluation.required_metadata_columns(metric_names))
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            f"Metadata {path} is missing required column(s): "
            f"{', '.join(missing)}. Required for this run: {', '.join(required)}."
        )
    return df


def _find_electrodes_tsv(bids_root: Path, patient_id: str) -> Path | None:
    """Glob a BIDS root for this patient's electrodes.tsv (sub-<patient_id>)."""
    matches = sorted(bids_root.rglob(f"sub-{patient_id}_electrodes.tsv"))
    return matches[0] if matches else None


def _to_utc_naive(ts) -> pd.Timestamp:
    ts = pd.Timestamp(ts)
    return ts.tz_convert("UTC").tz_localize(None) if ts.tz is not None else ts


def _seizure_onset_sec(seizure_start, meas_date, seizure_id: str) -> float:
    """Seizure onset in recording seconds = seizure_start - recording start."""
    if seizure_start is None:
        raise ValueError(
            f"seizure {seizure_id}: missing seizure_start_date_time in metadata."
        )
    if meas_date is None:
        raise ValueError(
            f"seizure {seizure_id}: recording has no start datetime (meas_date), "
            f"so seizure_start_date_time cannot be placed on the time axis."
        )
    return (_to_utc_naive(seizure_start) - _to_utc_naive(meas_date)).total_seconds()


def iter_seizures(
    metadata_path: Path,
    channel_map_path: Path | None = None,
    recordings_root: Path | None = None,
    *,
    bids_root: Path | None = None,
    region_prefix: str = "thal",
    metric_names: list[str] | None = None,
) -> Iterator[tuple[mne.io.BaseRaw, GroundTruth]]:
    """Yield (raw, truth) pairs for every seizure in the metadata CSV.

    Metadata columns are validated up front (core columns always; metric-specific
    columns when ``metric_names`` is given). If ``bids_root`` is given, each
    recording is replaced by its bipolar montage (built from
    ``sub-<patient_id>_electrodes.tsv`` found under the root). A seizure is
    skipped with a warning if its recording can't be loaded, its electrodes file
    is missing, the montage produces no channels, or it has no usable onset time.
    """
    df = load_metadata(metadata_path, metric_names)
    channel_maps = load_channel_map(channel_map_path) if channel_map_path else {}
    root = Path(recordings_root) if recordings_root else Path(".")

    for _, row in df.iterrows():
        patient_id = str(row.get("patient_id", ""))
        per_patient_map = channel_maps.get(patient_id, {})
        truth = GroundTruth.from_row(row, channel_map=per_patient_map)

        recording_path = root / row["recording_file"]
        try:
            raw = load_recording(recording_path)
        except Exception as exc:
            print(
                f"  WARNING: could not load recording {recording_path} for "
                f"seizure {truth.seizure_id}: {exc}. Skipping."
            )
            continue
        meas_date = raw.info.get("meas_date")

        if bids_root is not None:
            tsv = _find_electrodes_tsv(Path(bids_root), patient_id)
            if tsv is None:
                print(
                    f"  WARNING: no electrodes.tsv for patient {patient_id!r} "
                    f"under {bids_root}; skipping seizure {truth.seizure_id}."
                )
                continue
            try:
                raw = montage_mod.montage_recording(
                    raw, tsv, region_prefix=region_prefix or None
                )
            except montage_mod.EmptyMontageError as exc:
                # Recoverable: this recording lacks the mapped contacts. A
                # structurally invalid electrodes file raises plain ValueError,
                # which propagates as a hard error.
                print(
                    f"  WARNING: {exc} Skipping seizure {truth.seizure_id}."
                )
                continue

        try:
            truth.seizure_onset_sec = _seizure_onset_sec(
                truth.seizure_start, meas_date, truth.seizure_id
            )
        except ValueError as exc:
            print(f"  WARNING: {exc} Skipping seizure {truth.seizure_id}.")
            continue
        yield raw, truth
