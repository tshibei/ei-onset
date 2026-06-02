"""I/O for cohort-level metadata: per-seizure annotations and channel maps."""

import json
from collections.abc import Iterator
from pathlib import Path

import mne
import pandas as pd

from . import montage as montage_mod
from .bartolomei import load_recording
from .evaluation import GroundTruth


def load_channel_map(path: Path) -> dict[str, dict[str, list[str]]]:
    """Load a JSON file mapping patient_id -> {anatomy -> [contact, ...]}."""
    with open(path) as f:
        return json.load(f)


def load_metadata(path: Path) -> pd.DataFrame:
    """Load the per-seizure metadata CSV."""
    return pd.read_csv(path)


def _find_electrodes_tsv(bids_root: Path, patient_id: str) -> Path | None:
    """Glob a BIDS root for this patient's electrodes.tsv (sub-<patient_id>)."""
    matches = sorted(bids_root.rglob(f"sub-{patient_id}_electrodes.tsv"))
    return matches[0] if matches else None


def iter_seizures(
    metadata_path: Path,
    channel_map_path: Path | None = None,
    recordings_root: Path | None = None,
    *,
    bids_root: Path | None = None,
    region_prefix: str = "thal",
) -> Iterator[tuple[mne.io.BaseRaw, GroundTruth]]:
    """Yield (raw, truth) pairs for every seizure in the metadata CSV.

    If ``bids_root`` is given, each recording is replaced by its bipolar montage
    (built from ``sub-<patient_id>_electrodes.tsv`` found under the root). A
    seizure is skipped with a warning if its electrodes file is missing or the
    montage produces no channels.
    """
    df = load_metadata(metadata_path)
    channel_maps = load_channel_map(channel_map_path) if channel_map_path else {}
    root = Path(recordings_root) if recordings_root else Path(".")

    for _, row in df.iterrows():
        patient_id = str(row.get("patient_id", ""))
        per_patient_map = channel_maps.get(patient_id, {})
        truth = GroundTruth.from_row(row, channel_map=per_patient_map)
        raw = load_recording(root / row["recording_file"])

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
            except ValueError as exc:
                print(
                    f"  WARNING: {exc} Skipping seizure {truth.seizure_id}."
                )
                continue

        yield raw, truth
