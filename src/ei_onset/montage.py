"""Thalamic bipolar montage construction.

Turns a channel-mapping CSV into an overlapping bipolar montage and applies it
to an MNE recording to produce a C x T signal array for detection.

Pairs are formed within (patient, region, shaft, side), so a bipolar channel
never spans two electrode shafts or two hemispheres. Contacts that cannot form
a same-hemisphere pair (a solo contact, or the leftover at a shaft boundary) are
dropped.
"""

import re
from pathlib import Path

import mne
import numpy as np
import pandas as pd

# Single-contact name pattern: letter shaft prefix + trailing contact number.
_CONTACT_RE = re.compile(r"^([A-Za-z]+)(\d+)$")


class EmptyMontageError(ValueError):
    """The montage produced no channels for this recording.

    A recoverable, per-seizure condition (the recording simply lacks the mapped
    contacts, or the region filter excluded everything) — distinct from a
    structurally invalid electrodes file, which is a hard error.
    """


def normalize_channel_name(name: str) -> str:
    """Normalize a raw EEG channel label to the mapping's convention.

    Strips the amplifier ``POL`` prefix and hyphens, trims whitespace, and
    upper-cases, e.g. ``"POL A-TH1"`` -> ``"ATH1"``. Idempotent on names that
    are already clean.
    """
    return name.replace("POL", "").replace("-", "").strip().upper()


def _parse_shaft(channel_name: str) -> tuple[str, int]:
    """Split a contact name into (shaft prefix, contact number)."""
    m = _CONTACT_RE.match(channel_name)
    if not m:
        raise ValueError(
            f"Channel name {channel_name!r} does not match expected pattern "
            f"<letters><digits> (e.g. 'ATH1')."
        )
    return m.group(1), int(m.group(2))


def build_montage(mapping: pd.DataFrame) -> pd.DataFrame:
    """Build an overlapping bipolar montage from a channel mapping.

    Args:
        mapping: DataFrame with columns ``patient_id``, ``channel_name``,
            ``region``, ``side``. ``channel_name`` holds single contacts.

    Returns:
        DataFrame with one row per bipolar channel. Columns:
        ``patient_id``, ``bipolar_channel_name``, ``region``, ``side`` plus
        internal ``anode``/``cathode`` (normalized contact names) used to build
        signals. Solo contacts are dropped.
    """
    df = mapping.copy()
    df["channel_name"] = df["channel_name"].map(normalize_channel_name)

    # Clean side; grouping depends on it, so a blank side is an error.
    missing = df["side"].isna()
    df["side"] = df["side"].astype(str).str.strip()
    blank = missing | df["side"].str.lower().isin(["", "nan", "none", "<na>"])
    if blank.any():
        bad = df.loc[blank, ["patient_id", "region", "channel_name"]].to_string()
        raise ValueError(f"{int(blank.sum())} channel(s) have a blank side:\n{bad}")

    shaft_num = df["channel_name"].map(_parse_shaft)
    df["shaft"] = shaft_num.map(lambda sn: sn[0])
    df["contact_num"] = shaft_num.map(lambda sn: sn[1])

    rows = []
    for (pid, region, _shaft, side), grp in df.groupby(
        ["patient_id", "region", "shaft", "side"], sort=False
    ):
        contacts = grp.sort_values("contact_num")["channel_name"].tolist()
        # Overlapping adjacent pairs: (1-2), (2-3), (3-4), ... A solo contact
        # yields no pairs and is therefore dropped.
        for anode, cathode in zip(contacts[:-1], contacts[1:], strict=True):
            rows.append(
                {
                    "patient_id": pid,
                    "bipolar_channel_name": f"{anode}-{cathode}",
                    "region": region,
                    "side": side,
                    "anode": anode,
                    "cathode": cathode,
                }
            )

    return pd.DataFrame(
        rows,
        columns=[
            "patient_id",
            "bipolar_channel_name",
            "region",
            "side",
            "anode",
            "cathode",
        ],
    )


# BIDS electrodes.tsv columns -> the montage input schema.
_BIDS_COLUMN_MAP = {"name": "channel_name", "hemisphere": "side"}
_BIDS_SUBJECT_RE = re.compile(r"sub-([A-Za-z0-9]+)")


def load_bids_electrodes(
    tsv_path: Path, *, patient_id: str | None = None
) -> pd.DataFrame:
    """Read a BIDS ``electrodes.tsv`` into the montage input schema.

    Maps the BIDS columns ``name``/``region``/``hemisphere`` to
    ``channel_name``/``region``/``side`` and adds a ``patient_id`` column
    (derived from the ``sub-<label>`` filename unless given explicitly). The
    ``side`` value is passed through unchanged, including ``"n/a"``.

    Args:
        tsv_path: Path to a ``sub-<label>_electrodes.tsv`` file.
        patient_id: Overrides the patient id; defaults to the filename label.

    Returns:
        DataFrame with columns ``patient_id``, ``channel_name``, ``region``,
        ``side`` — ready for :func:`build_montage`.
    """
    tsv_path = Path(tsv_path)
    # keep_default_na=False so the literal BIDS "n/a" survives (not coerced to NaN).
    raw = pd.read_csv(tsv_path, sep="\t", keep_default_na=False)
    missing = [c for c in ("name", "region", "hemisphere") if c not in raw.columns]
    if missing:
        raise ValueError(
            f"Electrodes file {tsv_path.name} is missing required BIDS column(s): "
            f"{', '.join(missing)}. Expected name, region, hemisphere."
        )
    df = raw.rename(columns=_BIDS_COLUMN_MAP)

    if patient_id is None:
        m = _BIDS_SUBJECT_RE.match(tsv_path.name)
        patient_id = m.group(1) if m else tsv_path.stem
    df["patient_id"] = patient_id

    return df[["patient_id", "channel_name", "region", "side"]].reset_index(
        drop=True
    )


def apply_montage(
    raw: mne.io.BaseRaw,
    montage: pd.DataFrame,
    *,
    patient_id: str | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Apply a bipolar montage to a recording, returning a C x T signal array.

    Args:
        raw: Loaded MNE recording for a single patient.
        montage: Montage DataFrame from :func:`build_montage` (must include the
            ``anode``/``cathode`` columns).
        patient_id: If given, restrict the montage to this patient's rows.

    Returns:
        ``(signals, names)`` where ``signals`` is a ``(n_pairs, n_times)`` array
        of anode-minus-cathode differences and ``names`` are the corresponding
        ``bipolar_channel_name``s, in the same order. Bipolar channels whose
        anode or cathode is absent from this recording are dropped.
    """
    if patient_id is not None:
        montage = montage[montage["patient_id"] == patient_id]

    data = raw.get_data()
    index: dict[str, int] = {}
    collisions: dict[str, list[str]] = {}
    for i, ch in enumerate(raw.ch_names):
        norm = normalize_channel_name(ch)
        if norm in index:
            collisions.setdefault(norm, [raw.ch_names[index[norm]]]).append(ch)
        else:
            index[norm] = i
    if collisions:
        detail = "; ".join(
            f"{norm!r} <- {sources}" for norm, sources in collisions.items()
        )
        raise ValueError(
            f"{len(collisions)} normalized channel name(s) map to multiple raw "
            f"channels, which would make montage lookup ambiguous: {detail}"
        )

    signals, names, dropped = [], [], []
    for row in montage.itertuples(index=False):
        a_idx = index.get(row.anode)
        c_idx = index.get(row.cathode)
        if a_idx is None or c_idx is None:
            dropped.append(row.bipolar_channel_name)
            continue
        signals.append(data[a_idx] - data[c_idx])
        names.append(row.bipolar_channel_name)

    if dropped:
        print(
            f"  WARNING: dropped {len(dropped)} bipolar channel(s) with a "
            f"contact absent from the recording: {', '.join(dropped)}"
        )

    if not signals:
        return np.empty((0, data.shape[1]), dtype=data.dtype), []

    return np.vstack(signals).astype(data.dtype), names


def to_raw(
    signals: np.ndarray, names: list[str], sfreq: float
) -> mne.io.RawArray:
    """Wrap a C x T bipolar signal array in an MNE RawArray for detection.

    Lets the montage output feed directly into :func:`ei_onset.detect_onsets`.
    """
    info = mne.create_info(list(names), sfreq=sfreq, ch_types="eeg")
    return mne.io.RawArray(signals, info, verbose="ERROR")


def montage_recording(
    raw: mne.io.BaseRaw,
    electrodes_tsv: Path,
    *,
    region_prefix: str | None = "thal",
) -> mne.io.RawArray:
    """Build and apply a bipolar montage to a recording in one call.

    Loads the BIDS ``electrodes.tsv``, optionally keeps only regions whose name
    starts with ``region_prefix`` (default ``"thal"``; ``None``/``""`` keeps
    all), builds the overlapping bipolar montage, applies it to ``raw``, and
    returns a new :class:`mne.io.RawArray` of the bipolar signals — ready for
    :func:`ei_onset.detect_onsets`.

    Raises:
        EmptyMontageError: if the montage produces no channels (e.g. no matching
            regions, or no contact names present in the recording) — a
            recoverable, per-recording condition.
        ValueError: if the electrodes file is structurally invalid (missing
            required columns, blank side, unparseable contact name).
    """
    electrodes = load_bids_electrodes(electrodes_tsv)
    if region_prefix:
        electrodes = electrodes[electrodes["region"].str.startswith(region_prefix)]

    montage = build_montage(electrodes)
    signals, names = apply_montage(raw, montage)
    if not names:
        raise EmptyMontageError(
            f"Montage from {Path(electrodes_tsv).name} produced no channels "
            f"(region_prefix={region_prefix!r}). Check the region filter and "
            f"that contact names match the recording."
        )
    return to_raw(signals, names, sfreq=float(raw.info["sfreq"]))
