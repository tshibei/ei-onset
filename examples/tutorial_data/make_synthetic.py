"""Generate the synthetic tutorial recording + electrodes file.

Creates a tiny, non-patient iEEG fixture with thalamic-style depth contacts and
staggered rapid-discharge bursts, so `examples/tutorial.py` runs end to end (and
in CI) without any real patient data. Re-run to regenerate:

    uv run python examples/tutorial_data/make_synthetic.py
"""

from datetime import datetime, timezone
from pathlib import Path

import mne
import numpy as np
from scipy.signal import butter, sosfiltfilt

HERE = Path(__file__).parent
IEEG = HERE / "sub-TUT01" / "ieeg"  # BIDS: sub-<id>/ieeg/
SFREQ = 256.0
DURATION_S = 20.0
# Recording start datetime; the seizure onset is 4 s in (just before the 5-7 s
# bursts), recorded directly as seizure_onset_s = 4.0 in the events file.
MEAS_DATE = datetime(2024, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
SEIZURE_ONSET_S = 4.0
# Annotation for the synthetic seizure (matches the staggered bursts: posterior
# -> anterior -> medial). Region tokens are {L,R}_{electrodes-region}.
THALAMIC_ORDER = "L_thal_post;L_thal_ant;L_thal_mid"
THALAMIC_ONSET_TIMING_S = 1.0  # first thalamic onset (5 s) - seizure onset (4 s)
# Baseline low-pass cutoff (Hz): below the fast band (12.4 Hz) so the baseline
# energy ratio is low and flat -> a gamma burst stands out and small detection
# thresholds (like the package defaults) work.
BASELINE_CUTOFF_HZ = 6.0

# Depth contacts mirroring a real thalamic layout: anterior (ATH), medial/MD
# (MTH), posterior/pulvinar (PTH). Bipolar montage will yield ATH1-ATH2,
# MTH2-MTH3, MTH3-MTH4, PTH1-PTH2 (MTH1 is solo on the R side -> dropped).
CONTACTS = [
    ("ATH1", "ATH", "L", "thal_ant"),
    ("ATH2", "ATH", "L", "thal_ant"),
    ("MTH1", "MTH", "R", "thal_mid"),
    ("MTH2", "MTH", "L", "thal_mid"),
    ("MTH3", "MTH", "L", "thal_mid"),
    ("MTH4", "MTH", "L", "thal_mid"),
    ("PTH1", "PTH", "L", "thal_post"),
    ("PTH2", "PTH", "L", "thal_post"),
]

# Burst on a single contact of each pair so the bipolar difference carries it.
# Staggered onsets (PLV -> ANT -> MD) and graded amplitudes so a small threshold
# grid recovers all channels at low thresholds and fewer as the threshold rises.
# (contact, onset_s, amplitude)
BURSTS = [
    ("PTH1", 5.0, 6e-6),
    ("ATH1", 6.0, 3e-6),
    ("MTH2", 7.0, 1.5e-6),
    ("MTH4", 7.0, 1.0e-6),
]
BURST_LEN_S = 3.0
BURST_HZ = 40.0  # gamma -> raises the energy ratio


def _baseline(n_ch: int, n: int, rng: np.random.Generator) -> np.ndarray:
    """Low-pass-filtered noise: a flat, near-zero fast-band baseline so the
    energy ratio is small and steady (white noise would jitter and false-alarm)."""
    sos = butter(8, BASELINE_CUTOFF_HZ, btype="low", fs=SFREQ, output="sos")
    x = sosfiltfilt(sos, rng.standard_normal((n_ch, n)), axis=1)
    return x / x.std(axis=1, keepdims=True)


def main() -> None:
    rng = np.random.default_rng(0)
    n = int(DURATION_S * SFREQ)
    names = [c[0] for c in CONTACTS]
    data = _baseline(len(names), n, rng) * 1e-5

    bl = int(BURST_LEN_S * SFREQ)
    t = np.arange(bl) / SFREQ
    for contact, onset, amp in BURSTS:
        r = names.index(contact)
        s = int(onset * SFREQ)
        data[r, s : s + bl] += amp * np.sin(2 * np.pi * BURST_HZ * t)

    IEEG.mkdir(parents=True, exist_ok=True)

    info = mne.create_info(names, SFREQ, ch_types="eeg")
    raw = mne.io.RawArray(data, info, verbose="ERROR")
    raw.set_meas_date(MEAS_DATE)
    raw.export(
        IEEG / "sub-TUT01_recording-01_ieeg.edf",
        fmt="edf", overwrite=True, verbose="ERROR",
    )

    lines = ["name\tx\ty\tz\tsize\tgroup\themisphere\ttype\tregion"]
    for name, group, hemi, region in CONTACTS:
        lines.append(f"{name}\tn/a\tn/a\tn/a\tn/a\t{group}\t{hemi}\tdepth\t{region}")
    (IEEG / "sub-TUT01_electrodes.tsv").write_text("\n".join(lines) + "\n")

    # BIDS events.tsv: one row per seizure (onset in seconds + annotations).
    (IEEG / "sub-TUT01_recording-01_events.tsv").write_text(
        "seizure_onset_s\tseizure_id\tthalamic_order\tthalamic_onset_timing_s\n"
        f"{SEIZURE_ONSET_S}\t1\t{THALAMIC_ORDER}\t{THALAMIC_ONSET_TIMING_S}\n"
    )

    print("wrote sub-TUT01/ieeg/ recording, electrodes, and events.tsv")


if __name__ == "__main__":
    main()
