"""Thalamic bipolar montage construction.

Turns a channel-mapping CSV into an overlapping bipolar montage and applies it
to an MNE recording to produce a C x T signal array for detection.

Pairs are formed within (patient, shaft) from adjacent contacts (1-2, 2-3, ...),
so a bipolar channel never spans two electrode shafts but may cross hemispheres
(a depth electrode spanning the midline yields a cross-hemisphere pair). A solo
contact with no adjacent neighbour on its shaft is dropped.

Channels are labelled by the **one-contact rule**: a bipolar channel takes the
region and side of its first contact that is in a region of interest (the
anode when it is labelled, otherwise the cathode). Contacts are paired on the
full shaft *before* the region filter, so a pair with one thalamic contact and
one contact outside the thalamus (e.g. ``RAT1-RAT2`` with RAT2 unlabelled) is
kept and labelled from its thalamic contact.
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


def _in_region(region, region_prefix: str | None) -> bool:
    """True when ``region`` is a named region matching ``region_prefix``."""
    if pd.isna(region):
        return False
    region = str(region).strip()
    if not region or region.lower() == "n/a":
        return False
    return not region_prefix or region.startswith(region_prefix)


def _label_contact(
    a: dict, c: dict, region_prefix: str | None
) -> dict | None:
    """The contact a bipolar channel is labelled from (one-contact rule).

    Returns the first of (anode, cathode) that is in a region matching
    ``region_prefix`` and has a region token (:func:`region_label`); failing
    that, the first that is in a matching region at all (so its ``n/a`` side or
    unknown region still drops it from the channel map); ``None`` when neither
    contact is in a matching region.
    """
    in_roi = [x for x in (a, c) if _in_region(x["region"], region_prefix)]
    for x in in_roi:
        if region_label(x["region"], x["side"]) is not None:
            return x
    return in_roi[0] if in_roi else None


def build_montage(
    mapping: pd.DataFrame, *, region_prefix: str | None = None
) -> pd.DataFrame:
    """Build an overlapping bipolar montage from a channel mapping.

    Adjacent contacts on the same shaft (contact numbers ``n`` and ``n + 1``)
    are paired (1-2, 2-3, 3-4, ...), **allowing cross-hemisphere pairs** (e.g. a
    depth electrode that crosses the midline). Contacts are never paired across
    a gap in numbering. Each bipolar channel records both endpoints'
    region/side (``region_1``/``side_1`` for the anode, ``region_2``/``side_2``
    for the cathode).

    ``region``/``side`` follow the **one-contact rule**: they come from the
    first contact that is in a region matching ``region_prefix`` (the anode
    when it is labelled, otherwise the cathode), so contacts in different
    regions or hemispheres take the anode's label. When ``region_prefix`` is
    given, a pair is kept if at least one of its contacts is in a matching
    region; pairs with neither contact in one are dropped. ``None``/``""``
    matches any named region.

    Args:
        mapping: DataFrame with columns ``patient_id``, ``channel_name``,
            ``region``, ``side``. ``channel_name`` holds single contacts. Pass
            every contact on each shaft (not only those in the region of
            interest), so pairs with one contact outside it are formed.
        region_prefix: Keep only pairs with a contact whose region starts with
            this prefix (e.g. ``"thal"``), and label from that contact.

    Returns:
        DataFrame with one row per bipolar channel: ``patient_id``,
        ``bipolar_channel_name``, ``region``, ``side``, ``region_1``/``side_1``,
        ``region_2``/``side_2``, and internal ``anode``/``cathode`` (normalized
        contact names). Solo contacts (no adjacent neighbour) are dropped.
    """
    df = mapping.copy()
    df["channel_name"] = df["channel_name"].map(normalize_channel_name)
    # Pass side through (incl. "n/a"); a missing endpoint side just means that
    # endpoint gets no region token later (see region_label), not a hard error.
    df["side"] = df["side"].astype(str).str.strip()

    shaft_num = df["channel_name"].map(_parse_shaft)
    df["shaft"] = shaft_num.map(lambda sn: sn[0])
    df["contact_num"] = shaft_num.map(lambda sn: sn[1])

    rows = []
    for (pid, _shaft), grp in df.groupby(["patient_id", "shaft"], sort=False):
        contacts = grp.sort_values("contact_num").to_dict("records")
        # Overlapping adjacent pairs by contact number, across hemispheres. A
        # solo contact yields no pairs and is dropped.
        for a, c in zip(contacts[:-1], contacts[1:], strict=True):
            if c["contact_num"] != a["contact_num"] + 1:
                continue
            label = _label_contact(a, c, region_prefix)
            if label is None:
                if region_prefix:
                    continue
                label = a
            rows.append(
                {
                    "patient_id": pid,
                    "bipolar_channel_name": f"{a['channel_name']}-{c['channel_name']}",
                    "region": label["region"],
                    "side": label["side"],
                    "region_1": a["region"], "side_1": a["side"],
                    "region_2": c["region"], "side_2": c["side"],
                    "anode": a["channel_name"],
                    "cathode": c["channel_name"],
                }
            )

    return pd.DataFrame(
        rows,
        columns=[
            "patient_id", "bipolar_channel_name", "region", "side",
            "region_1", "side_1", "region_2", "side_2", "anode", "cathode",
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


def region_label(region: str, side: str) -> str | None:
    """Region token for a montage ``(region, side)``, or ``None`` to drop.

    Joins the hemisphere and the BIDS region verbatim as ``"{L|R}_{region}"``,
    e.g. ``("thal_ant", "L") -> "L_thal_ant"``. Returns ``None`` when the side is
    not a single hemisphere (e.g. ``n/a``) or the region is unknown (any region
    containing ``"unknown"``), so those channels never enter the region order or
    the metrics.
    """
    region = str(region).strip()
    hemi = str(side).strip().upper()
    if hemi not in ("L", "R") or "unknown" in region.lower():
        return None
    return f"{hemi}_{region}"


def build_region_channel_map(
    montage: pd.DataFrame, keep_names: list[str] | None = None
) -> dict[str, list[str]]:
    """Group bipolar channels by region token.

    Each bipolar channel is attributed to a single region token from its
    ``region``+``side`` — the one-contact rule of :func:`build_montage` (the
    anode when it is labelled, otherwise the cathode): a cross-hemisphere pair
    like ``MTH1-MTH2`` (anode on the right) maps to ``R_thal_mid`` only. Channels
    with no label (unknown region / ``n/a`` side) are dropped. If ``keep_names`` is
    given, only those channels are kept (the survivors of
    :func:`apply_montage`), so the map matches the channels actually detected on.
    """
    survivors = set(keep_names) if keep_names is not None else None
    cmap: dict[str, list[str]] = {}
    for row in montage.itertuples(index=False):
        name = row.bipolar_channel_name
        if survivors is not None and name not in survivors:
            continue
        label = region_label(row.region, row.side)
        if label is None:
            continue
        cmap.setdefault(label, []).append(name)
    return cmap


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
) -> tuple[mne.io.RawArray, dict[str, list[str]]]:
    """Build and apply a bipolar montage to a recording in one call.

    Loads the BIDS ``electrodes.tsv``, builds the overlapping bipolar montage on
    every contact, keeps the pairs with at least one contact whose region
    starts with ``region_prefix`` (default ``"thal"``; ``None``/``""`` keeps
    all) and labels them by the one-contact rule (see :func:`build_montage`),
    applies it to ``raw``, and
    returns ``(montaged_raw, channel_map)``: a new :class:`mne.io.RawArray` of
    the bipolar signals (ready for :func:`ei_onset.detect_onsets`) and the
    region token -> bipolar channel map derived from the montage (see
    :func:`build_region_channel_map`), restricted to the channels that survived.

    Raises:
        EmptyMontageError: if the montage produces no channels (e.g. no matching
            regions, or no contact names present in the recording) — a
            recoverable, per-recording condition.
        ValueError: if the electrodes file is structurally invalid (missing
            required columns, blank side, unparseable contact name).
    """
    electrodes = load_bids_electrodes(electrodes_tsv)
    montage = build_montage(electrodes, region_prefix=region_prefix or None)
    signals, names = apply_montage(raw, montage)
    if not names:
        raise EmptyMontageError(
            f"Montage from {Path(electrodes_tsv).name} produced no channels "
            f"(region_prefix={region_prefix!r}). Check the region filter and "
            f"that contact names match the recording."
        )
    channel_map = build_region_channel_map(montage, keep_names=names)
    return to_raw(signals, names, sfreq=float(raw.info["sfreq"])), channel_map
