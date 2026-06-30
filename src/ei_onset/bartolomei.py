"""Energy ratio + Page-Hinkley CUSUM + Epileptogenicity Index.

Implements Bartolomei, Chauvel, Wendling (2008), "Epileptogenicity of brain
structures in human temporal lobe epilepsy", Brain 131(7):1818-1830.
"""

from dataclasses import dataclass
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from scipy.signal import filtfilt, iirnotch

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

# Energy-ratio sliding window: 1.0 s window, 0.25 s step.
WINDOW_SEC = 1.0
STEP_SEC = 0.25

# Length (seconds) of the post-onset detection window. The change-point search
# runs over windows aligned to the seizure onset: [onset, onset + DETECTION_SEC].
DETECTION_SEC = 180.0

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


@dataclass
class EnergyRatio:
    """Per-channel energy-ratio signals for one recording (parameter-free).

    This is the costly, parameter-independent part of detection. Computing it
    once and sweeping the cheap Page-Hinkley CUSUM over it (see
    :func:`detect_from_energy_ratio`) avoids recomputing the FFTs for every
    ``(bias, threshold)`` combination in a grid search.

    ``er_signals``/``er_times`` are sliding windows over the whole recording
    (``er_times`` are window-start times), used for EI integration and plotting.
    When the recording is computed with an onset (``start_sec``),
    ``det_signals``/``det_times`` hold the change-point search input: windows over
    ``[onset, onset + DETECTION_SEC]`` with ``det_times[0] == onset``.
    """

    er_signals: dict[str, np.ndarray]
    er_times: np.ndarray
    sfreq: float
    channel_names: list[str]
    source_file: Path
    det_signals: dict[str, np.ndarray] | None = None
    det_times: np.ndarray | None = None


def compute_energy_ratio(
    raw: mne.io.BaseRaw,
    *,
    window_sec: float = WINDOW_SEC,
    step_sec: float = STEP_SEC,
    picks: list[str] | None = None,
    start_sec: float | None = None,
    notch_freq: float | None = 60.0,
) -> EnergyRatio:
    """Sliding-window energy ratio per channel — the costly, param-free step.

    An FFT per window per channel; depends only on the signal, not on the
    detector parameters, so it can be computed once and reused across a sweep.
    If ``start_sec`` is given, also computes the change-point search input
    (``det_signals``/``det_times``): windows over ``[start_sec, start_sec +
    DETECTION_SEC]`` (the first window starts at the onset). ``det_times`` are
    window-start times.

    ``notch_freq`` (default 60 Hz, set ``None`` to disable) applies a zero-phase
    IIR notch (``scipy.signal.iirnotch`` Q=30 + ``filtfilt``) before the
    energy-ratio windows are computed — notch only; no bandpass, no CAR. The notch
    is linear, so notching the bipolar montage equals notching the monopolar
    signal first.
    """
    data = raw.get_data(picks=picks)
    sfreq = float(raw.info["sfreq"])
    if notch_freq is not None:
        # Zero-phase IIR notch (iirnotch Q=30 + filtfilt) along the time axis
        # (data is (n_channels, n_times)).
        b, a = iirnotch(notch_freq / (0.5 * sfreq), 30.0)
        data = filtfilt(b, a, data, axis=-1)
    ch_names = list(raw.ch_names if picks is None else picks)

    er_signals: dict[str, np.ndarray] = {}
    er_times = np.array([])

    det_signals: dict[str, np.ndarray] | None = None
    det_times: np.ndarray | None = None
    if start_sec is not None:
        det_signals = {}
        win = int(round(window_sec * sfreq))
        onset_idx = max(int(round(start_sec * sfreq)), 0)
        det_start_sec = onset_idx / sfreq
        det_end = min(
            data.shape[1], onset_idx + int(round(DETECTION_SEC * sfreq)) + win
        )

    for ch_idx, ch_name in enumerate(ch_names):
        er, er_times = _energy_ratio(data[ch_idx], sfreq, window_sec, step_sec=step_sec)
        er_signals[ch_name] = er
        if det_signals is not None:
            seg = data[ch_idx][onset_idx:det_end]
            det_er, _ = _energy_ratio(seg, sfreq, window_sec, step_sec=step_sec)
            det_signals[ch_name] = det_er

    if det_signals:
        n_det = len(next(iter(det_signals.values())))
        # Window-start times relative to the recording (det_times[0] == onset).
        det_times = det_start_sec + np.arange(n_det) * step_sec

    return EnergyRatio(
        er_signals=er_signals,
        er_times=er_times,
        sfreq=sfreq,
        channel_names=ch_names,
        source_file=(
            Path(raw.filenames[0])
            if raw.filenames and raw.filenames[0]
            else Path("unknown")
        ),
        det_signals=det_signals,
        det_times=det_times,
    )


def detect_from_energy_ratio(
    er: EnergyRatio,
    *,
    bias: float = 0.1,
    threshold: float = 20.0,
    start_sec: float | None = None,
) -> DetectionResult:
    """Page-Hinkley change-point search over a precomputed energy ratio.

    With an onset (``er`` built with ``start_sec``), the search runs on the
    onset-aligned detection windows (``er.det_signals``): the first window starts
    at the onset, and a change point in it (i.e. at the onset itself) is not
    counted — a detection must be strictly post-onset. Without an onset the search
    runs over the whole-recording energy ratio. The full energy ratio is always
    retained for EI integration/plotting.
    """
    onset_aligned = start_sec is not None and er.det_signals is not None
    detections: list[Detection] = []
    for ch_name in er.channel_names:
        if onset_aligned:
            sig, times = er.det_signals[ch_name], er.det_times
        elif start_sec is not None:
            mask = er.er_times >= start_sec
            sig, times = er.er_signals[ch_name][mask], er.er_times[mask]
        else:
            sig, times = er.er_signals[ch_name], er.er_times

        alarm_idx, onset_idx = _page_hinkley(sig, bias=bias, threshold=threshold)
        if alarm_idx is None or onset_idx is None:
            continue
        # A change point in the first (onset) window is not post-onset; drop it.
        if start_sec is not None and onset_idx == 0:
            continue

        detections.append(
            Detection(
                channel=ch_name,
                onset_time=float(times[onset_idx]),
                alarm_time=float(times[alarm_idx]),
                detection_value=float(sig[onset_idx]),
            )
        )

    return DetectionResult(
        detections=sorted(detections, key=lambda d: d.onset_time),
        sfreq=er.sfreq,
        channel_names=list(er.channel_names),
        er_signals=er.er_signals,
        er_times=er.er_times,
        source_file=er.source_file,
    )


def detect_onsets(
    raw: mne.io.BaseRaw,
    *,
    window_sec: float = WINDOW_SEC,
    step_sec: float = STEP_SEC,
    bias: float = 0.1,
    threshold: float = 20.0,
    picks: list[str] | None = None,
    start_sec: float | None = None,
    notch_freq: float | None = 60.0,
) -> DetectionResult:
    """Detect rapid-discharge onsets per channel (energy ratio + Page-Hinkley).

    Thin wrapper over :func:`compute_energy_ratio` + :func:`detect_from_energy_ratio`.
    For a parameter sweep, call those two directly so the energy ratio is
    computed once (see :func:`ei_onset.tuning.grid_search`).
    """
    er = compute_energy_ratio(
        raw, window_sec=window_sec, step_sec=step_sec, picks=picks,
        start_sec=start_sec, notch_freq=notch_freq,
    )
    return detect_from_energy_ratio(
        er, bias=bias, threshold=threshold, start_sec=start_sec,
    )

def compute_EI(
    er: np.ndarray,
    er_times: np.ndarray,
    onset_time_sec: float,
    seizure_onset_sec: float,
    *,
    summation_sec: float = EI_SUMMATION_SEC,
    tau: float = 1.0,
) -> float:
    """Epileptogenicity index for one channel (Bartolomei et al. 2008).

    EI = sum(ER over [N_di, N_di + H]) / (N_di - N_0 + tau), where N_di is this
    channel's onset time (the Page-Hinkley change point), N_0 the seizure onset,
    and H the post-onset summation window. Channels recruited earlier with
    stronger high-frequency energy score higher. A channel detected before the
    seizure onset (negative latency) is treated as not engaged and returns NaN.
    """
    latency = onset_time_sec - seizure_onset_sec
    if latency < 0:
        return float("nan")
    window = (er_times >= onset_time_sec) & (
        er_times <= onset_time_sec + summation_sec
    )
    energy_ratio_sum = float(np.nansum(er[window]))
    return energy_ratio_sum / (latency + tau)


def ei_dataframe(
    result: DetectionResult,
    seizure_onset_sec: float,
) -> pd.DataFrame:
    """Per-channel detection table with EI columns (latency from seizure onset).

    Columns: the Detection fields plus ``raw_ei``, ``normalized_ei`` (negatives
    clipped to 0 before scaling to the strongest channel), and
    ``ei_window_truncated`` (the 5 s summation window runs past the recording).
    """
    df = result.to_dataframe()
    if df.empty:
        return df
    df["raw_ei"] = [
        compute_EI(
            result.er_signals[d.channel], result.er_times,
            d.onset_time, seizure_onset_sec,
        )
        for d in result.detections
    ]
    clipped = df["raw_ei"].clip(lower=0)
    max_ei = float(np.nanmax(clipped)) if clipped.notna().any() else 0.0
    df["normalized_ei"] = clipped / max_ei if max_ei > 0 else 0.0
    recording_end = float(result.er_times[-1]) if len(result.er_times) else 0.0
    df["ei_window_truncated"] = [
        d.onset_time + EI_SUMMATION_SEC > recording_end for d in result.detections
    ]
    return df

def load_recording(path: Path) -> mne.io.BaseRaw:
    """Load an EEG recording via MNE (EDF, FIF, BrainVision, ...)."""
    return mne.io.read_raw(path, preload=True, verbose="ERROR")


def _energy_ratio(signal, sfreq, window_sec, step_sec):
    step = int(round(step_sec * sfreq))
    win = int(round(window_sec * sfreq))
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
        times[i] = (i * step) / sfreq  # window-start time

    return er, times


def _clean_series(x):
    """Copy, drop all-NaN/flat series, fill NaNs with the median. None if unusable."""
    if len(x) < 2:
        return None
    clean = x.copy().astype(np.float64)
    nans = np.isnan(clean)
    if nans.all():
        return None
    if nans.any():
        clean[nans] = np.nanmedian(clean)
    if np.nanstd(clean) < 1e-10:
        return None
    return clean


def _cusum_trajectory(clean, bias):
    """Page-Hinkley cumulative sum U[i] = U[i-1] + (x[i] - mean[0..i] - bias).

    The running empirical mean is initialised from sample 0 so it isn't off by one.
    Returns the full trajectory (no early stop) — shared by detection and the
    diagnostic plot.
    """
    n = len(clean)
    cumsum = np.zeros(n)
    running_sum = float(clean[0])
    for i in range(1, n):
        running_sum += clean[i]
        cumsum[i] = cumsum[i - 1] + clean[i] - running_sum / (i + 1) - bias
    return cumsum


def _page_hinkley(x, *, bias, threshold):
    """Page-Hinkley alarm + change-point on the CUSUM trajectory.

    The change point is the index of the running minimum of the CUSUM reached
    before the alarm trips (CUSUM minus its running min exceeds ``threshold``).
    """
    clean = _clean_series(x)
    if clean is None:
        return None, None

    cumsum = _cusum_trajectory(clean, bias)
    min_cumsum = 0.0
    min_idx = 0
    for i in range(1, len(clean)):
        if cumsum[i] < min_cumsum:
            min_cumsum = cumsum[i]
            min_idx = i
        if cumsum[i] - min_cumsum > threshold:
            return i, min_idx
    return None, None
