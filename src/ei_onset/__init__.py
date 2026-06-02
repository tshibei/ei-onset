"""ei-onset: rapid-discharge onset detection for intracranial EEG."""

from .bartolomei import Detection, DetectionResult, detect_onsets, load_recording

__version__ = "0.1.0"

__all__ = ["Detection", "DetectionResult", "detect_onsets", "load_recording"]
