"""Shared pytest fixtures."""

import mne
import numpy as np
import pytest


@pytest.fixture
def synthetic_raw():
    """3-channel synthetic recording; channel A1 has a fast-activity burst at t=15s."""
    sfreq = 256
    duration = 30
    n = int(sfreq * duration)
    rng = np.random.default_rng(0)
    data = rng.standard_normal((3, n)) * 1e-5
    burst_start = int(15.0 * sfreq)
    burst_len = int(2 * sfreq)
    t = np.arange(burst_len) / sfreq
    data[0, burst_start:burst_start + burst_len] += 5e-5 * np.sin(2 * np.pi * 40 * t)
    info = mne.create_info(["A1", "B1", "C1"], sfreq=sfreq, ch_types="eeg")
    return mne.io.RawArray(data, info, verbose="ERROR")
