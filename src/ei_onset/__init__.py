"""ei-onset: rapid-discharge onset detection for intracranial EEG."""

from .bartolomei import Detection, DetectionResult, detect_onsets, load_recording
from .evaluation import GroundTruth, available, evaluate, register
from .montage import (
    apply_montage,
    build_montage,
    load_bids_electrodes,
    montage_recording,
    normalize_channel_name,
    to_raw,
)
from .tuning import grid_search

__version__ = "0.1.0"

__all__ = [
    "Detection",
    "DetectionResult",
    "detect_onsets",
    "load_recording",
    "GroundTruth",
    "register",
    "evaluate",
    "available",
    "grid_search",
    "normalize_channel_name",
    "build_montage",
    "load_bids_electrodes",
    "apply_montage",
    "to_raw",
    "montage_recording",
]
