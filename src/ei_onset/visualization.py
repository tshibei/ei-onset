"""Bartolomei-style visualizations."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from .bartolomei import DetectionResult, _clean_series, _cusum_trajectory


def plot_traces_with_detections(
    raw,
    result: DetectionResult,
    *,
    window: tuple[float, float] | None = None,
    title: str | None = None,
) -> plt.Figure:
    """Stacked EEG traces with vertical lines at detected onsets."""
    onset_times = {d.channel: d.onset_time for d in result.detections}
    ordered = sorted(
        result.channel_names,
        key=lambda c: onset_times.get(c, float("inf")),
    )
    data = raw.get_data(picks=ordered)
    sfreq = raw.info["sfreq"]
    times = np.arange(data.shape[1]) / sfreq
    if window is not None:
        mask = (times >= window[0]) & (times <= window[1])
        times = times[mask]
        data = data[:, mask]

    fig, ax = plt.subplots(figsize=(12, max(4, 0.3 * len(ordered))))
    offset = np.std(data) * 6
    for i, ch in enumerate(ordered):
        ax.plot(times, data[i] - i * offset, lw=0.5, color="black")
        if ch in onset_times:
            ax.axvline(onset_times[ch], color="red", alpha=0.4, lw=0.8)
    ax.set_yticks([-i * offset for i in range(len(ordered))])
    ax.set_yticklabels(ordered)
    ax.set_xlabel("Time (s)")
    ax.set_title(title or "EEG traces with detected onsets")
    fig.tight_layout()
    return fig


def plot_cusum_diagnostic(
    result: DetectionResult,
    biases: list[float],
    thresholds: list[float],
    *,
    seizure_onset_sec: float | None = None,
    patient_id: str | None = None,
    seizure_id: str | None = None,
    channels: list[str] | None = None,
) -> plt.Figure:
    """Diagnostic to choose grid points: per channel, the CUSUM trajectory for
    each candidate bias (does it drift down then rise?) and the alarm statistic
    (CUSUM minus its running min) with candidate thresholds as lines.

    The CUSUM is computed on the post-onset window (``er_times >=
    seizure_onset_sec``) to match the detector; the red line marks the seizure
    onset. Title/labels carry the patient and seizure id.
    """
    chans = channels or list(result.er_signals)
    t_full = result.er_times
    colors = plt.cm.viridis(np.linspace(0, 0.95, len(biases)))
    fig, axes = plt.subplots(
        len(chans), 2, figsize=(14, max(3, 3 * len(chans))), squeeze=False, sharex=True
    )

    for row, ch in enumerate(chans):
        mask = (
            t_full >= seizure_onset_sec
            if seizure_onset_sec is not None
            else np.ones_like(t_full, bool)
        )
        t = t_full[mask]
        clean = _clean_series(result.er_signals[ch][mask])
        ax_cs, ax_s = axes[row, 0], axes[row, 1]
        if clean is not None:
            for b, c in zip(biases, colors, strict=True):
                cs = _cusum_trajectory(clean, b)
                ax_cs.plot(t, cs, color=c, lw=1.0, label=f"bias={b:g}")
                ax_s.plot(t, cs - np.minimum.accumulate(cs), color=c, lw=1.0)
        for thr in thresholds:
            ax_s.axhline(thr, color="grey", ls=":", lw=0.7)
            ax_s.text(t[-1] if len(t) else 0, thr, f" λ={thr:g}",
                      va="center", fontsize=7, color="grey")
        if seizure_onset_sec is not None:
            for ax in (ax_cs, ax_s):
                ax.axvline(seizure_onset_sec, color="red", lw=1.0, alpha=0.6)
        ax_cs.set_ylabel(f"{ch}\nCUSUM U")
        ax_s.set_yscale("symlog", linthresh=0.01)
        if row == 0:
            ax_cs.set_title("CUSUM trajectory (drifts down, then rises at onset)")
            ax_s.set_title("Alarm statistic U − running-min (fires when > λ)")
            ax_cs.legend(fontsize=7, ncol=2, loc="lower left")

    axes[-1, 0].set_xlabel("Time (s)")
    axes[-1, 1].set_xlabel("Time (s)")
    label = " ".join(p for p in (patient_id, seizure_id) if p)
    fig.suptitle(
        f"CUSUM diagnostic{(' — ' + label) if label else ''} (red = seizure onset)"
    )
    fig.tight_layout()
    return fig


def plot_er_signal(result: DetectionResult, channel: str) -> plt.Figure:
    """Energy-ratio time series for one channel with onset marker."""
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(result.er_times, result.er_signals[channel], lw=0.8)
    for d in result.detections:
        if d.channel == channel:
            ax.axvline(d.onset_time, color="red", lw=1.0, label="onset (Nd)")
            ax.axvline(d.alarm_time, color="orange", lw=1.0, ls="--", label="alarm")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("ER (fast / slow)")
    ax.set_title(f"Energy ratio: {channel}")
    ax.legend(loc="upper right")
    fig.tight_layout()
    return fig


def plot_spectrogram(raw, channel: str, around: float, span: float = 10.0) -> plt.Figure:
    """Time-frequency spectrogram around a time point on one channel."""
    from scipy.signal import spectrogram

    sfreq = raw.info["sfreq"]
    data = raw.get_data(picks=[channel])[0]
    start = max(0, int((around - span) * sfreq))
    stop = min(len(data), int((around + span) * sfreq))
    f, t, sxx = spectrogram(data[start:stop], fs=sfreq, nperseg=int(sfreq * 0.25))
    t = t + (start / sfreq)

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.pcolormesh(t, f, 10 * np.log10(sxx + 1e-12), shading="auto")
    ax.axvline(around, color="red", lw=1.0)
    ax.set_ylim(0, 120)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")
    ax.set_title(f"Spectrogram: {channel}")
    fig.tight_layout()
    return fig


def plot_propagation(result: DetectionResult) -> plt.Figure:
    """Horizontal lollipop: channel vs detection time, sorted by latency."""
    detections = sorted(result.detections, key=lambda d: d.onset_time)
    fig, ax = plt.subplots(figsize=(8, max(3, 0.25 * len(detections))))
    for i, d in enumerate(detections):
        ax.hlines(i, 0, d.onset_time, color="grey", lw=0.5)
        ax.plot(d.onset_time, i, "o", color="red")
    ax.set_yticks(range(len(detections)))
    ax.set_yticklabels([d.channel for d in detections])
    ax.invert_yaxis()
    ax.set_xlabel("Onset time (s)")
    ax.set_title("Detection propagation order")
    fig.tight_layout()
    return fig
