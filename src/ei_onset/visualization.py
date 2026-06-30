"""Bartolomei-style visualizations."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D

from .bartolomei import (
    DetectionResult,
    _clean_series,
    _cusum_trajectory,
    ei_dataframe,
)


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
        len(chans), 2, figsize=(14, max(3, 3 * len(chans))), squeeze=False,
        sharex=True, constrained_layout=True,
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


def plot_summary(
    raw,
    result: DetectionResult,
    *,
    window: tuple[float, float] | None = None,
    seizure_onset_sec: float | None = None,
    title: str | None = None,
) -> plt.Figure:
    """Three stacked panels sharing one time axis (Bartolomei layout):

    1. raw traces, one offset row per channel, channel names as y labels;
    2. per-channel energy ratio, the channel name at the left of each row and a
       shared 'Energy ratio' group label;
    3. a per-channel ER heatmap, each channel a single band normalised to
       ``[0, 1]`` by its own in-window peak (so every channel's recruitment is
       visible) with a 0 -> 1 colorbar.

    When ``seizure_onset_sec`` is given, a right-side bar chart adds the
    Epileptogenicity Index per channel: bars are ``normalized_ei`` (0 -> 1,
    coloured by value) annotated with the raw EI; non-recruited channels show
    ``n/a``.

    Channels are ordered by detected onset (earliest at top) so the rows align
    across panels. ``window=(start, stop)`` sets the shared x-limits; the seizure
    onset (``seizure_onset_sec``) is drawn as a dashed line across all panels.
    """
    onset = {d.channel: d for d in result.detections}
    ordered = sorted(
        result.channel_names,
        key=lambda c: onset[c].onset_time if c in onset else float("inf"),
    )
    n = len(ordered)
    t_er = result.er_times
    if window is None:
        window = (float(t_er.min()), float(t_er.max()))

    # With EI shown, narrow the panels to make room for the bar chart on the
    # right and move the heatmap colorbar to a horizontal bar at the bottom.
    show_ei = seizure_onset_sec is not None
    right = 0.78 if show_ei else 0.89
    bottom = 0.14 if show_ei else 0.08

    fig = plt.figure(figsize=(12, max(6.0, 1.2 * n + 2)))
    outer = fig.add_gridspec(
        3, 1, height_ratios=[1.5, 1.1, 1.1], hspace=0.22,
        left=0.13, right=right, top=0.93, bottom=bottom,
    )
    ax_tr = fig.add_subplot(outer[0])
    er_axes = [fig.add_subplot(spec, sharex=ax_tr)
               for spec in outer[1].subgridspec(n, 1, hspace=0.0)]
    hm_axes = [fig.add_subplot(spec, sharex=ax_tr)
               for spec in outer[2].subgridspec(n, 1, hspace=0.0)]

    # 1. stacked raw traces, channel names as y-tick labels. Restrict to the
    # window so the channel spacing and y-autoscale reflect only the displayed
    # data -- plotting the whole recording lets out-of-window extremes squash
    # the traces into a thin band.
    data = raw.get_data(picks=ordered)
    times = np.arange(data.shape[1]) / raw.info["sfreq"]
    tmask = (times >= window[0]) & (times <= window[1])
    twin, dwin = times[tmask], data[:, tmask]
    offset = float(np.std(dwin) * 6) or 1.0
    for i, ch in enumerate(ordered):
        ax_tr.plot(twin, dwin[i] - i * offset, lw=0.5, color="black")
        d = onset.get(ch)
        if d is not None:  # detection mark within this channel's band only
            ax_tr.vlines(d.onset_time, -i * offset - 0.45 * offset,
                         -i * offset + 0.45 * offset, color="red", lw=1.3)
    ax_tr.set_yticks([-i * offset for i in range(n)])
    ax_tr.set_yticklabels(ordered)
    ax_tr.set_xlim(*window)
    ax_tr.set_title(title or "Detection summary")
    ax_tr.tick_params(labelbottom=False)

    # 2. per-channel energy ratio; channel name at the left of each row. Window
    # the signal too so each row's y-autoscale fits the displayed segment.
    er_mask = (t_er >= window[0]) & (t_er <= window[1])
    t_er_w = t_er[er_mask]
    for ax, ch in zip(er_axes, ordered, strict=True):
        ax.plot(t_er_w, result.er_signals[ch][er_mask], lw=0.7, color="black")
        ax.text(0.008, 0.5, ch, transform=ax.transAxes, ha="left",
                va="center", fontsize=7)
        d = onset.get(ch)
        if d is not None:
            ax.axvline(d.onset_time, color="red", lw=1.3)
        ax.set_yticks([])
        ax.tick_params(labelbottom=False)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    # 3. per-channel ER heatmap, each channel normalised to [0, 1] by its own
    # in-window peak so every channel's recruitment is visible.
    mask = (t_er >= window[0]) & (t_er <= window[1])
    im = None
    for j, (ax, ch) in enumerate(zip(hm_axes, ordered, strict=True)):
        sig = result.er_signals[ch]
        cmax = float(sig[mask].max()) if mask.any() else 0.0
        band = (sig / (cmax or 1.0)).clip(0, 1)[None, :]
        im = ax.imshow(
            band, aspect="auto", cmap="jet", vmin=0, vmax=1, origin="lower",
            extent=[float(t_er[0]), float(t_er[-1]), 0, 1], alpha=0.5,
        )
        d = onset.get(ch)
        if d is not None:  # detection mark on this channel's band
            ax.axvline(d.onset_time, color="red", lw=1.3)
        ax.text(0.008, 0.5, ch, transform=ax.transAxes, ha="left",
                va="center", fontsize=7, color="black")
        ax.set_yticks([])
        if j < n - 1:
            ax.tick_params(labelbottom=False)
    hm_axes[-1].set_xlabel("Time (s)")
    hm_axes[-1].set_xlim(*window)

    # Seizure onset across every panel, and the rotated group labels.
    if seizure_onset_sec is not None:
        for ax in (ax_tr, *er_axes, *hm_axes):
            ax.axvline(seizure_onset_sec, color="orange", lw=1.0, ls="--", alpha=0.7)

    # Figure-level legend for the marker lines, placed above the panels so it
    # reads as applying to all of them (not just the traces).
    handles = []
    if onset:
        handles.append(Line2D([0], [0], color="red", lw=1.3, label="detected onset"))
    if seizure_onset_sec is not None:
        handles.append(Line2D([0], [0], color="orange", lw=1.0, ls="--",
                              label="seizure onset"))
    if handles:
        fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(right, 0.995),
                   ncol=len(handles), fontsize=8, frameon=False)
    for spec in (outer[1], outer[2]):
        box = spec.get_position(fig)
        fig.text(0.05, box.y0 + box.height / 2, "Energy ratio",
                 rotation=90, va="center", ha="center", fontsize=10)

    hm_box = outer[2].get_position(fig)
    if not show_ei:
        cax = fig.add_axes((right + 0.015, hm_box.y0, 0.015, hm_box.height))
        fig.colorbar(im, cax=cax).set_label(
            "Energy ratio (per-channel norm.)", fontsize=8)
        return fig

    # Heatmap colorbar -> horizontal bar under the panels.
    cax = fig.add_axes((0.30, 0.05, 0.32, 0.016))
    fig.colorbar(im, cax=cax, orientation="horizontal").set_label(
        "Energy ratio (per-channel norm.)", fontsize=8)

    # EI bar chart on the right, aligned row-for-row with the heatmap channels.
    ei_df = ei_dataframe(result, seizure_onset_sec)
    ei_by_ch = {
        r.channel: (r.normalized_ei, r.raw_ei)
        for r in ei_df.itertuples(index=False)
    } if not ei_df.empty else {}
    ei_ax = fig.add_axes((0.80, hm_box.y0, 0.12, hm_box.height))
    for i, ch in enumerate(ordered):
        norm, raw_ei = ei_by_ch.get(ch, (float("nan"), float("nan")))
        if norm == norm:  # not NaN -> recruited with a defined EI
            ei_ax.barh(i, norm, height=0.8, color=plt.cm.jet(norm))
            ei_ax.text(1.05, i, f"{norm:.2f} (raw {raw_ei:.0f})",
                       transform=ei_ax.get_yaxis_transform(), va="center",
                       ha="left", fontsize=6, clip_on=False)
        else:
            ei_ax.text(1.05, i, "n/a", transform=ei_ax.get_yaxis_transform(),
                       va="center", ha="left", fontsize=6, color="grey",
                       clip_on=False)
    ei_ax.set_ylim(n - 0.5, -0.5)  # channel 0 (earliest) at top, like the heatmap
    ei_ax.set_xlim(0, 1)
    ei_ax.set_xticks([0, 1])
    ei_ax.tick_params(labelsize=6)
    ei_ax.set_yticks([])
    ei_ax.set_title("EI", fontsize=9)

    # Colorbar for the bar colours (same normalized EI scale as the bar length).
    ei_sm = ScalarMappable(norm=Normalize(0, 1), cmap=plt.cm.jet)
    ei_sm.set_array([])
    ei_cax = fig.add_axes((0.80, 0.05, 0.12, 0.016))
    fig.colorbar(ei_sm, cax=ei_cax, orientation="horizontal").set_label(
        "EI (normalized)", fontsize=8)
    return fig
