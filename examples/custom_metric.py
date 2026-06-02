"""Demonstrate registering a user-defined metric."""

from ei_onset import GroundTruth, evaluate, register
from ei_onset.bartolomei import detect_onsets, load_recording


@register("n_thalamic_detections")
def n_thalamic_detections(result, truth):
    """Higher = more thalamic channels fired."""
    thalamic_contacts = {c for contacts in truth.channel_map.values() for c in contacts}
    return float(sum(1 for d in result.detections if d.channel in thalamic_contacts))


if __name__ == "__main__":
    raw = load_recording("examples/data/sample.edf")
    truth = GroundTruth(
        seizure_id="sz_001",
        thalamic_order=[frozenset({"LANT"}), frozenset({"LPLV"})],
        thalamic_onset="LANT",
        thalamic_onset_timing_s=7.0,
        channel_map={"LANT": ["A1"], "LPLV": ["B1"]},
    )
    result = detect_onsets(raw)
    print(evaluate(result, truth, ["n_thalamic_detections"]))
