"""Tests for the Bartolomei detection pipeline."""

import numpy as np

from ei_onset import detect_onsets
from ei_onset.bartolomei import compute_EI


def test_compute_EI_matches_formula():
    # ER sampled every 0.5s; summation window [N_di, N_di + 5s).
    er_times = np.arange(0, 10, 0.5)
    er = np.ones_like(er_times)
    # Channel detected at t=2s, earliest detection at t=1s -> latency 1s, tau 1.
    ei = compute_EI(er, er_times, detection_time_sec=2.0, earliest_detection_sec=1.0)
    # Samples in [2.0, 7.0): t = 2.0, 2.5, ..., 6.5 -> 10 samples, each ER=1.
    expected = 10.0 / (1.0 + 1.0)
    assert ei == expected


def test_compute_EI_earliest_channel_scores_higher():
    er_times = np.arange(0, 10, 0.5)
    er = np.ones_like(er_times)
    # Same energy; the earliest-recruited channel (latency 0) outscores a later one.
    earliest = compute_EI(er, er_times, detection_time_sec=1.0, earliest_detection_sec=1.0)
    later = compute_EI(er, er_times, detection_time_sec=4.0, earliest_detection_sec=1.0)
    assert earliest > later


def test_detects_channel_with_burst(synthetic_raw):
    result = detect_onsets(synthetic_raw, window_sec=1.0, step_sec=0.25, threshold=5.0)
    channels = {d.channel for d in result.detections}
    assert "A1" in channels


def test_no_detection_on_high_threshold(synthetic_raw):
    result = detect_onsets(synthetic_raw, window_sec=1.0, step_sec = 0.25, threshold=1e6)
    assert result.detections == []
