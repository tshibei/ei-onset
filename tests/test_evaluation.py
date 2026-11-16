"""Tests for the metric registry and built-in metrics."""

from pathlib import Path

import numpy as np
import pytest

from ei_onset import GroundTruth, available, evaluate, register, validate_metric
from ei_onset.bartolomei import Detection, DetectionResult
from ei_onset.evaluation import region_order


def _make_result(detections):
    return DetectionResult(
        detections=detections,
        sfreq=256.0,
        channel_names=[d.channel for d in detections],
        er_signals={},
        er_times=np.array([]),
        source_file=Path("test"),
    )


def _make_truth(**kwargs):
    defaults = dict(
        seizure_id="sz_001",
        thalamic_order=[frozenset({"L_thal_ant"}), frozenset({"L_thal_post"})],
        thalamic_onset_timing_s=7.0,
        channel_map={
            "L_thal_ant": ["A1"],
            "L_thal_post": ["B1"],
            "L_thal_mid": ["C1"],
            "R_thal_mid": ["D1"],
        },
    )
    defaults.update(kwargs)
    return GroundTruth(**defaults)


_ORDER_MAP = {
    "L_thal_ant": ["A1"], "L_thal_post": ["B1"], "L_thal_mid": ["C1", "C2"], "R_thal_mid": [],
}


def test_region_order_ranks_by_min_onset():
    # L_thal_mid's onset is the min over its two channels (4.0, not 8.0); seizure at 2.0.
    result = _make_result([
        Detection("B1", 3.0, 2.5, 5.0),   # L_thal_post
        Detection("C2", 8.0, 7.5, 5.0),   # L_thal_mid (later channel)
        Detection("C1", 4.0, 3.5, 5.0),   # L_thal_mid (earlier channel -> region onset)
        Detection("A1", 6.0, 5.5, 5.0),   # L_thal_ant
    ])
    order, timing = region_order(result, _ORDER_MAP, 2.0)
    assert order == "L_thal_post;L_thal_mid;L_thal_ant"
    assert timing == 1.0  # 3.0 (earliest region) - 2.0 (seizure onset)


def test_region_order_groups_ties_and_excludes_undetected():
    # B1/A1 within 0.25 s -> tied rank, '/'-joined and alphabetized; R_thal_mid has no
    # contacts and L_thal_mid has no detection, so both are absent from the order.
    result = _make_result([
        Detection("B1", 3.0, 2.5, 5.0),   # L_thal_post
        Detection("A1", 3.1, 2.6, 5.0),   # L_thal_ant (tied with L_thal_post)
    ])
    order, timing = region_order(result, _ORDER_MAP, 2.0)
    assert order == "L_thal_ant/L_thal_post"
    assert timing == pytest.approx(1.0)


def test_region_order_empty_when_nothing_detected():
    assert region_order(_make_result([]), _ORDER_MAP, 2.0) == ("", None)


def test_thalamic_order_correct():
    result = _make_result([
        Detection("A1", 10.0, 9.5, 5.0),
        Detection("B1", 12.0, 11.5, 5.0),
    ])
    scores = evaluate(result, _make_truth(), ["thalamic_order_pairwise_agreement"])
    assert scores["thalamic_order_pairwise_agreement"] == 1.0


def test_thalamic_order_inverted():
    result = _make_result([
        Detection("A1", 12.0, 11.5, 5.0),
        Detection("B1", 10.0, 9.5, 5.0),
    ])
    scores = evaluate(result, _make_truth(), ["thalamic_order_pairwise_agreement"])
    assert scores["thalamic_order_pairwise_agreement"] == 0.0


def test_thalamic_order_clinical_tie_matched_by_predicted_tie():
    # Truth: MD sides tied at rank 1. Detections place them 0.1 s apart -> tied.
    truth = _make_truth(
        thalamic_order=[
            frozenset({"L_thal_ant"}),
            frozenset({"L_thal_mid", "R_thal_mid"}),
            frozenset({"L_thal_post"}),
        ],
    )
    result = _make_result([
        Detection("A1", 1.0, 0.5, 5.0),    # L_thal_ant
        Detection("C1", 5.0, 4.5, 5.0),    # L_thal_mid
        Detection("D1", 5.1, 4.6, 5.0),    # R_thal_mid (within 0.25 s -> tied)
        Detection("B1", 9.0, 8.5, 5.0),    # L_thal_post
    ])
    scores = evaluate(result, truth, ["thalamic_order_pairwise_agreement"])
    assert scores["thalamic_order_pairwise_agreement"] == 1.0


def test_thalamic_order_clinical_tie_broken_by_predicted_sequence():
    # Truth ties the MD sides; detections separate them by >0.25 s -> that pair disagrees.
    truth = _make_truth(
        thalamic_order=[
            frozenset({"L_thal_ant"}),
            frozenset({"L_thal_mid", "R_thal_mid"}),
            frozenset({"L_thal_post"}),
        ],
    )
    result = _make_result([
        Detection("A1", 1.0, 0.5, 5.0),
        Detection("C1", 5.0, 4.5, 5.0),    # L_thal_mid at 5.0
        Detection("D1", 6.0, 5.5, 5.0),    # R_thal_mid at 6.0 (not tied)
        Detection("B1", 9.0, 8.5, 5.0),
    ])
    scores = evaluate(result, truth, ["thalamic_order_pairwise_agreement"])
    # 6 unordered pairs; the MD-side pair disagrees (clinical tied vs predicted
    # L_first). The other 5 pairs all agree with the rank order.
    assert scores["thalamic_order_pairwise_agreement"] == 5 / 6


def test_md_involvement_true_negative():
    # Default thalamic_order has no L_thal_mid/R_thal_mid -> derived is_md_involved=False.
    # No detection on L_thal_mid/R_thal_mid contacts -> detected_md=False. Match.
    result = _make_result([Detection("A1", 10.0, 9.5, 5.0)])
    scores = evaluate(result, _make_truth(), ["md_involvement_accuracy"])
    assert scores["md_involvement_accuracy"] == 1.0


def test_md_involvement_true_positive():
    # R_thal_mid in thalamic_order -> derived is_md_involved=True.
    # Detection on R_thal_mid contact -> detected_md=True. Match.
    truth = _make_truth(
        thalamic_order=[
            frozenset({"L_thal_ant"}),
            frozenset({"L_thal_post"}),
            frozenset({"R_thal_mid"}),
        ],
    )
    result = _make_result([Detection("D1", 5.0, 4.5, 5.0)])
    scores = evaluate(result, truth, ["md_involvement_accuracy"])
    assert scores["md_involvement_accuracy"] == 1.0


def test_md_involvement_false_positive():
    # No MD in order -> derived False, but algorithm fired on R_thal_mid -> mismatch.
    result = _make_result([Detection("D1", 5.0, 4.5, 5.0)])
    scores = evaluate(result, _make_truth(), ["md_involvement_accuracy"])
    assert scores["md_involvement_accuracy"] == 0.0


def test_md_involvement_false_negative():
    # L_thal_mid in order -> derived True, but no detection on either MD -> mismatch.
    truth = _make_truth(thalamic_order=[frozenset({"L_thal_ant"}), frozenset({"L_thal_mid"})])
    result = _make_result([Detection("A1", 5.0, 4.5, 5.0)])
    scores = evaluate(result, truth, ["md_involvement_accuracy"])
    assert scores["md_involvement_accuracy"] == 0.0


def test_md_order_agreement_exact_match():
    truth = _make_truth(
        thalamic_order=[
            frozenset({"L_thal_ant"}),
            frozenset({"L_thal_mid"}),
            frozenset({"R_thal_mid"}),
        ],
    )
    result = _make_result([
        Detection("A1", 1.0, 0.5, 5.0),
        Detection("C1", 5.0, 4.5, 5.0),    # L_thal_mid first
        Detection("D1", 7.0, 6.5, 5.0),    # R_thal_mid later
    ])
    scores = evaluate(result, truth, ["md_order_agreement"])
    assert scores["md_order_agreement"] == 1.0


def test_md_order_agreement_neither_match():
    truth = _make_truth(thalamic_order=[frozenset({"L_thal_ant"}), frozenset({"L_thal_post"})])
    result = _make_result([Detection("A1", 1.0, 0.5, 5.0)])
    scores = evaluate(result, truth, ["md_order_agreement"])
    assert scores["md_order_agreement"] == 1.0


def test_md_order_agreement_bilateral_vs_unilateral():
    # Truth: bilateral L_first. Prediction: only L_thal_mid detected -> L_only. Partial credit.
    truth = _make_truth(
        thalamic_order=[
            frozenset({"L_thal_ant"}),
            frozenset({"L_thal_mid"}),
            frozenset({"R_thal_mid"}),
        ],
    )
    result = _make_result([
        Detection("A1", 1.0, 0.5, 5.0),
        Detection("C1", 5.0, 4.5, 5.0),    # only L_thal_mid
    ])
    scores = evaluate(result, truth, ["md_order_agreement"])
    assert scores["md_order_agreement"] == 0.5


def test_md_order_agreement_tied_vs_sequential():
    # Truth: tied MD sides. Prediction: L then R with a > tolerance gap -> L_first.
    truth = _make_truth(
        thalamic_order=[frozenset({"L_thal_ant"}), frozenset({"L_thal_mid", "R_thal_mid"})],
    )
    result = _make_result([
        Detection("A1", 1.0, 0.5, 5.0),
        Detection("C1", 5.0, 4.5, 5.0),
        Detection("D1", 6.0, 5.5, 5.0),    # 1 s gap -> not tied
    ])
    scores = evaluate(result, truth, ["md_order_agreement"])
    assert scores["md_order_agreement"] == 0.5


def test_md_order_agreement_opposite_direction():
    # Truth: L_first. Prediction: R_first. Partial credit.
    truth = _make_truth(
        thalamic_order=[
            frozenset({"L_thal_ant"}),
            frozenset({"L_thal_mid"}),
            frozenset({"R_thal_mid"}),
        ],
    )
    result = _make_result([
        Detection("A1", 1.0, 0.5, 5.0),
        Detection("D1", 5.0, 4.5, 5.0),    # R_thal_mid before L_thal_mid
        Detection("C1", 7.0, 6.5, 5.0),
    ])
    scores = evaluate(result, truth, ["md_order_agreement"])
    assert scores["md_order_agreement"] == 0.5


def test_md_order_agreement_l_only_vs_r_only():
    # Truth: L_only. Prediction: R_only. No partial credit.
    truth = _make_truth(
        thalamic_order=[frozenset({"L_thal_ant"}), frozenset({"L_thal_mid"})],
    )
    result = _make_result([
        Detection("A1", 1.0, 0.5, 5.0),
        Detection("D1", 5.0, 4.5, 5.0),    # R_thal_mid only
    ])
    scores = evaluate(result, truth, ["md_order_agreement"])
    assert scores["md_order_agreement"] == 0.0


def test_md_order_agreement_predicted_tie_via_tolerance():
    # Truth: tied. Prediction: L_thal_mid and R_thal_mid detected within 0.25 s -> tied. Match.
    truth = _make_truth(
        thalamic_order=[frozenset({"L_thal_ant"}), frozenset({"L_thal_mid", "R_thal_mid"})],
    )
    result = _make_result([
        Detection("A1", 1.0, 0.5, 5.0),
        Detection("C1", 5.0, 4.5, 5.0),
        Detection("D1", 5.2, 4.7, 5.0),    # 0.2 s gap -> tied
    ])
    scores = evaluate(result, truth, ["md_order_agreement"])
    assert scores["md_order_agreement"] == 1.0


def test_md_order_agreement_registered():
    assert "md_order_agreement" in available()


def test_thalamic_onset_timing_region_agnostic_within_tolerance():
    # Reference semantics: the earliest detected onset (any region), as a latency
    # from the seizure onset, vs the annotated thalamic-onset latency. The
    # annotated first region need NOT be the one detected.
    truth = _make_truth(
        thalamic_order=[frozenset({"L_thal_post"}), frozenset({"L_thal_ant"})],
        thalamic_onset_timing_s=3.0,
        seizure_onset_sec=0.0,
    )
    # L_thal_post (annotated first) is not detected; R_thal_mid is earliest at
    # 3.0 s -> latency 3.0 -> |3.0 - 3.0| <= 5 -> 1.0. The score uses the earliest
    # detected onset, not the annotated first region.
    result = _make_result([
        Detection("D1", 3.0, 2.5, 5.0),      # R_thal_mid, earliest
        Detection("C1", 8.0, 7.5, 5.0),      # L_thal_mid later
    ])
    scores = evaluate(result, truth, ["thalamic_onset_timing_within5s"])
    assert scores["thalamic_onset_timing_within5s"] == 1.0


def test_thalamic_onset_timing_out_of_tolerance():
    truth = _make_truth(
        thalamic_order=[frozenset({"L_thal_post"})],
        thalamic_onset_timing_s=3.0,
        seizure_onset_sec=0.0,
    )
    # Earliest detection latency 20 s -> |20 - 3| = 17 > 5 -> 0.0.
    result = _make_result([Detection("D1", 20.0, 19.5, 5.0)])
    scores = evaluate(result, truth, ["thalamic_onset_timing_within5s"])
    assert scores["thalamic_onset_timing_within5s"] == 0.0


def test_thalamic_onset_timing_nan_without_detections():
    truth = _make_truth(
        thalamic_order=[frozenset({"L_thal_post"})],
        thalamic_onset_timing_s=3.0, seizure_onset_sec=0.0,
    )
    s = evaluate(_make_result([]), truth, ["thalamic_onset_timing_within5s"])
    assert np.isnan(s["thalamic_onset_timing_within5s"])


def test_thalamic_onset_jaccard_first_rank_overlap():
    # First-rank overlap (not full set): annotated first onset {L_thal_post};
    # predicted first rank {L_thal_post, L_thal_mid} (tied within tol) -> 1/2.
    truth = _make_truth(
        thalamic_order=[frozenset({"L_thal_post"}), frozenset({"L_thal_ant"})],
    )
    result = _make_result([
        Detection("B1", 1.0, 0.5, 5.0),      # L_thal_post (first)
        Detection("C1", 1.1, 0.6, 5.0),      # L_thal_mid (within 0.25 s -> tied first)
        Detection("A1", 5.0, 4.5, 5.0),      # L_thal_ant later
    ])
    scores = evaluate(result, truth, ["thalamic_onset_jaccard"])
    assert scores["thalamic_onset_jaccard"] == 0.5


def test_thalamic_onset_jaccard_perfect_first_rank():
    truth = _make_truth(
        thalamic_order=[frozenset({"L_thal_post"}), frozenset({"L_thal_ant"})],
    )
    result = _make_result([
        Detection("B1", 1.0, 0.5, 5.0),      # L_thal_post first, alone
        Detection("A1", 5.0, 4.5, 5.0),      # L_thal_ant much later (not tied)
    ])
    scores = evaluate(result, truth, ["thalamic_onset_jaccard"])
    assert scores["thalamic_onset_jaccard"] == 1.0


def test_custom_metric_registers_and_runs():
    @register("always_one")
    def _always_one(result, truth):
        return 1.0

    assert "always_one" in available()
    result = _make_result([Detection("A1", 10.0, 9.5, 5.0)])
    assert evaluate(result, _make_truth(), ["always_one"])["always_one"] == 1.0


def test_validate_metric_accepts_nan_return():
    # NaN is a valid abstention, not an error.
    validate_metric("abstainer", lambda result, truth: float("nan"))


def test_validate_metric_rejects_non_number():
    with pytest.raises(ValueError, match="must return a real number"):
        validate_metric("stringy", lambda result, truth: "high")


def test_validate_metric_rejects_bool():
    with pytest.raises(ValueError, match="must return a real number"):
        validate_metric("booly", lambda result, truth: True)


def test_validate_metric_rejects_wrong_signature():
    with pytest.raises(TypeError, match="metric\\(result, truth\\)"):
        validate_metric("one_arg", lambda result: 1.0)


def test_register_rejects_bad_metric_at_definition():
    with pytest.raises(ValueError, match="must return a real number"):
        @register("bad_at_register")
        def _bad(result, truth):
            return "nope"

    assert "bad_at_register" not in available()


# ── Strict 250 ms ties (seizure-transitions 2026-11-13 revision, Q9) ─────────

_GRID_MAP = {"L_thal_ant": ["A1"], "L_thal_mid": ["C1"], "L_thal_post": ["B1"]}


@pytest.mark.parametrize("onset, t0", [(9.75, 10.0), (2.3, 12.0)])
def test_region_order_strict_ties_one_grid_step_apart(onset, t0):
    # Onsets exactly one 0.25 s step apart never tie, whatever the float
    # rounding of the latencies (the legacy rule tied A/B for one onset and
    # B/C for the other).
    result = _make_result([
        Detection("A1", t0, t0, 5.0),
        Detection("C1", t0 + 0.25, t0, 5.0),
        Detection("B1", t0 + 0.5, t0, 5.0),
    ])
    order, _ = region_order(result, _GRID_MAP, onset)
    assert order == "L_thal_ant;L_thal_mid;L_thal_post"


def test_region_order_strict_ties_within_a_step():
    result = _make_result([
        Detection("A1", 10.0, 10.0, 5.0),
        Detection("C1", 10.2, 10.0, 5.0),   # < 0.25 s from the group start -> tie
        Detection("B1", 10.3, 10.0, 5.0),   # >= 0.25 s from the group start -> next
    ])
    order, _ = region_order(result, _GRID_MAP, 9.0)
    assert order == "L_thal_ant/L_thal_mid;L_thal_post"


def test_region_order_legacy_tie_rule_kept():
    result = _make_result([
        Detection("A1", 10.0, 10.0, 5.0),
        Detection("C1", 10.25, 10.0, 5.0),
    ])
    order, _ = region_order(result, _GRID_MAP, 9.75, tie_rule="legacy")
    assert order == "L_thal_ant/L_thal_mid"   # float rounding ties this gap
    with pytest.raises(ValueError):
        region_order(result, _GRID_MAP, 9.75, tie_rule="nope")


def test_md_order_agreement_one_step_apart_is_sequential():
    # LMD and RMD one 0.25 s step apart: L_first under the strict rule.
    truth = _make_truth(
        thalamic_order=[frozenset({"L_thal_mid"}), frozenset({"R_thal_mid"})],
        seizure_onset_sec=9.75,
    )
    result = _make_result([
        Detection("C1", 10.0, 10.0, 5.0),
        Detection("D1", 10.25, 10.0, 5.0),
    ])
    assert evaluate(result, truth, ["md_order_agreement"])["md_order_agreement"] == 1.0
