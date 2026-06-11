"""Discover seizures from a BIDS iEEG dataset and yield (raw, ground-truth) pairs.

A dataset is a directory of ``sub-<id>/`` folders. Each seizure is a row in a
``sub-<id>/ieeg/sub-<id>_recording-NN_events.tsv`` file (onset in seconds +
annotations). The recording is the matching ``ieeg`` ``.edf`` when present
locally, otherwise it is resolved from ``sub-<id>/sub-<id>_scans.tsv`` (a
relative ``source_path`` joined with the ``RECORDINGS_ROOT`` environment
variable at load time). Electrodes come from ``sub-<id>/ieeg/sub-<id>_electrodes.tsv``.
"""

import os
import re
from collections.abc import Iterator
from pathlib import Path

import mne
import pandas as pd

from . import evaluation
from . import montage as montage_mod
from .bartolomei import load_recording
from .evaluation import GroundTruth

RECORDINGS_ROOT_ENV = "RECORDINGS_ROOT"
_EVENTS_RE = re.compile(r"^sub-(?P<pid>[A-Za-z0-9]+)_(?P<rec>recording-[A-Za-z0-9]+)_events\.tsv$")


def _to_utc_naive(ts) -> pd.Timestamp:
    ts = pd.Timestamp(ts)
    return ts.tz_convert("UTC").tz_localize(None) if ts.tz is not None else ts


def _resolve_recording(events_file: Path, pid: str, rec: str) -> Path | None:
    """Locate the recording for one events file: local ieeg edf, else scans.tsv.

    Returns the local ``ieeg`` ``.edf`` if it exists; otherwise reads the
    patient's ``scans.tsv`` for the recording's ``source_path`` and joins it with
    ``$RECORDINGS_ROOT``. Returns ``None`` (caller warns and skips) when neither
    is available — including when an external recording is listed but
    ``RECORDINGS_ROOT`` is unset.
    """
    ieeg = events_file.parent
    local = [
        p for p in ieeg.glob(f"sub-{pid}_{rec}_ieeg.*")
        if p.suffix.lower() != ".json"
    ]
    if local:
        return local[0]

    scans = ieeg.parent / f"sub-{pid}_scans.tsv"
    if not scans.exists():
        return None
    df = pd.read_csv(scans, sep="\t")
    match = df[df["filename"] == f"ieeg/sub-{pid}_{rec}_ieeg.edf"]
    if match.empty:
        return None
    source_path = str(match.iloc[0]["source_path"])

    root = os.environ.get(RECORDINGS_ROOT_ENV)
    if not root:
        print(
            f"  WARNING: recording for sub-{pid} {rec} is external "
            f"({source_path}) but ${RECORDINGS_ROOT_ENV} is not set; skipping."
        )
        return None
    return Path(root) / source_path


def _events_files(
    dataset_root: Path, subjects: list[str] | None
) -> list[Path]:
    """Events files to process: all ``sub-*`` by default, or only ``subjects``.

    A requested subject may be given with or without the ``sub-`` prefix
    (``sub-S1`` or ``S1``). A subject with no events file is warned about and
    skipped (it simply contributes nothing).
    """
    if subjects is None:
        return sorted(dataset_root.glob("sub-*/ieeg/*_events.tsv"))

    files: list[Path] = []
    for s in subjects:
        label = s if s.startswith("sub-") else f"sub-{s}"
        found = sorted((dataset_root / label / "ieeg").glob("*_events.tsv"))
        if not found:
            print(
                f"  WARNING: no events for subject {label!r} under "
                f"{dataset_root}; skipping."
            )
        files.extend(found)
    return files


def iter_seizures(
    dataset_root: Path,
    *,
    subjects: list[str] | None = None,
    region_prefix: str = "thal",
    metric_names: list[str] | None = None,
) -> Iterator[tuple[mne.io.BaseRaw, GroundTruth]]:
    """Yield (raw, truth) pairs for every seizure in a BIDS dataset.

    Scans ``dataset_root`` for ``sub-*/ieeg/*_events.tsv`` (or only the given
    ``subjects`` — folder labels like ``sub-S1`` or bare ids like ``S1``). For
    each file the patient id comes from the ``sub-<id>`` folder, the recording
    from :func:`_resolve_recording`, and onset + annotations from the events
    rows. Each recording is replaced by its bipolar montage (from
    ``sub-<id>/ieeg/sub-<id>_electrodes.tsv``) and ``truth.channel_map`` is the
    region map derived from that montage (tokens like ``L_thal_ant``).

    If ``metric_names`` is given, each events file is checked up front for the
    columns those metrics need (e.g. ``thalamic_order``); a missing column is a
    hard error. A seizure is skipped with a warning if its recording can't be
    loaded/located, its electrodes file is missing, or the montage is empty.
    """
    dataset_root = Path(dataset_root)
    required = (
        sorted(evaluation.required_metadata_columns(metric_names))
        if metric_names else []
    )

    for events_file in _events_files(dataset_root, subjects):
        m = _EVENTS_RE.match(events_file.name)
        if m is None:
            continue
        pid, rec = m.group("pid"), m.group("rec")

        events = pd.read_csv(events_file, sep="\t")
        missing = [c for c in required if c not in events.columns]
        if missing:
            raise ValueError(
                f"{events_file} is missing required column(s): "
                f"{', '.join(missing)} (needed by the requested metrics)."
            )

        electrodes = events_file.parent / f"sub-{pid}_electrodes.tsv"
        if not electrodes.exists():
            print(
                f"  WARNING: no electrodes.tsv for sub-{pid}; "
                f"skipping {events_file.name}."
            )
            continue

        recording_path = _resolve_recording(events_file, pid, rec)
        if recording_path is None:
            print(f"  WARNING: no recording for sub-{pid} {rec}; skipping.")
            continue
        try:
            raw = load_recording(recording_path)
        except Exception as exc:
            print(
                f"  WARNING: could not load recording {recording_path} for "
                f"sub-{pid} {rec}: {exc}. Skipping."
            )
            continue

        try:
            raw, channel_map = montage_mod.montage_recording(
                raw, electrodes, region_prefix=region_prefix or None
            )
        except montage_mod.EmptyMontageError as exc:
            # Recoverable: this recording lacks the mapped contacts. A
            # structurally invalid electrodes file raises plain ValueError,
            # which propagates as a hard error.
            print(f"  WARNING: {exc} Skipping sub-{pid} {rec}.")
            continue

        # to_dict("records") keeps each column's dtype (iterrows would upcast a
        # whole row to float when, e.g., thalamic_order is blank, turning
        # seizure_id 1 into 1.0).
        for row in events.to_dict("records"):
            truth = GroundTruth.from_events_row(
                row, patient_id=pid, recording_file=str(recording_path),
                channel_map=channel_map,
            )
            yield raw, truth
