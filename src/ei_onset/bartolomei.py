"""Energy ratio + Page-Hinkley CUSUM + Epileptogenicity Index.

Implements Bartolomei, Chauvel, Wendling (2008), "Epileptogenicity of brain
structures in human temporal lobe epilepsy", Brain 131(7):1818-1830.
"""

from dataclasses import dataclass
from pathlib import Path

import mne
import numpy as np
import pandas as pd

# Frequency bands (Hz), half-open [low, high). From Bartolomei et al. (2008).
BANDS: dict[str, tuple[float, float]] = {
    "theta": (3.5, 7.4),
    "alpha": (7.4, 12.4),
    "beta": (12.4, 24.0),
    "gamma": (24.0, 97.0),
}

# Numerator/denominator of the energy ratio.
ER_FAST_BANDS = ("beta", "gamma")
ER_SLOW_BANDS = ("theta", "alpha")

WINDOW_SEC = 1.0
STEP_SEC = 0.25

# Post-detection window (seconds) over which the energy ratio is summed for EI.
EI_SUMMATION_SEC = 5.0

@dataclass
class Detection:
    """A single onset detection on one channel."""

    channel: str
    onset_time: float
    alarm_time: float
    detection_value: float


@dataclass
class DetectionResult:
    """All detections for one recording, plus signals needed for plotting."""

    detections: list[Detection]
    sfreq: float
    channel_names: list[str]
    er_signals: dict[str, np.ndarray]
    er_times: np.ndarray
    source_file: Path

    def to_dataframe(self) -> pd.DataFrame:
            return pd.DataFrame([d.__dict__ for d in self.detections])


def detect_onsets(
    raw: mne.io.BaseRaw,
    *,
    window_sec: float = WINDOW_SEC,
    step_sec: float = STEP_SEC,
    bias: float = 0.1,
    threshold: float = 20.0,
    picks: list[str] | None = None,
) -> DetectionResult:
    """Detect rapid-discharge onsets per channel."""
    data = raw.get_data(picks=picks)
    sfreq = float(raw.info["sfreq"])
    ch_names = raw.ch_names if picks is None else picks

    detections: list[Detection] = []
    er_signals: dict[str, np.ndarray] = {}
    er_times = np.array([])

    for ch_idx, ch_name in enumerate(ch_names):
        er, er_times = _energy_ratio(data[ch_idx], sfreq, window_sec, step_sec=step_sec)
        er_signals[ch_name] = er

        alarm_idx, onset_idx = _page_hinkley(er, bias=bias, threshold=threshold)
        if alarm_idx is None or onset_idx is None:
            continue

        detections.append(
            Detection(
                channel=ch_name,
                onset_time=float(er_times[onset_idx]),
                alarm_time=float(er_times[alarm_idx]),
                detection_value=float(er[onset_idx]),
            )
        )

    return DetectionResult(
        detections=sorted(detections, key=lambda d: d.onset_time),
        sfreq=sfreq,
        channel_names=list(ch_names),
        er_signals=er_signals,
        er_times=er_times,
        source_file=(
            Path(raw.filenames[0])
            if raw.filenames and raw.filenames[0]
            else Path("unknown")
        ),
    )

def compute_EI(
    er: np.ndarray,
    er_times: np.ndarray,
    onset_time_sec: float,
    earliest_onset_sec: float,
    *,
    summation_sec: float = EI_SUMMATION_SEC,
    tau: float = 1.0,
) -> float:
    """Epileptogenicity index for one channel (Bartolomei et al. 2008).

    EI = 1/(N_di - N_0 + tau) * sum(ER over [N_di, N_di + H]), where N_di is
    this channel's onset time (the Page-Hinkley change point), N_0 the earliest
    onset time across channels, and H the post-onset summation window. Channels
    recruited earlier with stronger high-frequency energy score higher.
    """
    window = (er_times >= onset_time_sec) & (
        er_times < onset_time_sec + summation_sec
    )
    energy_ratio_sum = float(np.nansum(er[window]))
    latency = onset_time_sec - earliest_onset_sec
    return energy_ratio_sum / (latency + tau)

def load_recording(path: Path) -> mne.io.BaseRaw:
    """Load an EEG recording via MNE (EDF, FIF, BrainVision, ...)."""
    return mne.io.read_raw(path, preload=True, verbose="ERROR")


def _energy_ratio(signal, sfreq, window_sec, step_sec):
    step = int(step_sec * sfreq)
    win = int(window_sec * sfreq)
    step = max(step, 1)
    n_windows = (len(signal) - win) // step + 1
    er = np.empty(n_windows)
    times = np.empty(n_windows)
    for i in range(n_windows):
        seg = signal[i * step : i * step + win]
        seg = seg - np.mean(seg)

        X = np.fft.rfft(seg)
        psd = np.abs(X) ** 2 / len(seg)
        freqs = np.fft.rfftfreq(len(seg), d=1 / sfreq)

        energies = {
            name: psd[(freqs >= lo) & (freqs < hi)].sum()
            for name, (lo, hi) in BANDS.items()
        }
        fast = sum(energies[b] for b in ER_FAST_BANDS)
        slow = sum(energies[b] for b in ER_SLOW_BANDS)

        er[i] = fast / (slow + 1e-12)
        times[i] = (i * step + win / 2) / sfreq

    return er, times


def _page_hinkley(x, *, bias, threshold):
    if len(x) < 2:
        return None, None
    
    clean = x.copy().astype(np.float64)
    nans = np.isnan(clean)
    if nans.all():
        return None, None
    if nans.any():
        clean[nans] = np.nanmedian(clean)
    if np.nanstd(clean) < 1e-10:
        return None, None


    mean = np.zeros_like(clean)
    cumsum = np.zeros_like(clean)
    min_cumsum = 0.0
    min_idx = 0
    running_sum = float(clean[0])  # seed with sample 0 so the mean isn't off by one
    for i in range(1, len(clean)):
        running_sum += clean[i]
        mean[i] = running_sum / (i + 1)  # empirical mean of clean[0..i]
        cumsum[i] = cumsum[i - 1] + clean[i] - mean[i] - bias
    
        if cumsum[i] < min_cumsum:
            min_cumsum = cumsum[i]
            min_idx = i
        if cumsum[i] - min_cumsum > threshold:
            return i, min_idx
    return None, None
