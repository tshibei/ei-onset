"""ei-onset: rapid-discharge onset detection for intracranial EEG."""

from .bartolomei import (
    Detection,
    DetectionResult,
    compute_EI,
    detect_onsets,
    ei_dataframe,
    load_recording,
)
from .evaluation import (
    GroundTruth,
    available,
    evaluate,
    load_plugin,
    register,
    validate_metric,
)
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
    "compute_EI",
    "ei_dataframe",
    "load_recording",
    "GroundTruth",
    "register",
    "validate_metric",
    "load_plugin",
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
