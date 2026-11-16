"""Clinician-metric scorers and the metric registry."""

import importlib.util
import numbers
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd

from .bartolomei import Detection, DetectionResult

# Region tokens for the medial-dorsal thalamus, per hemisphere. Region tokens
# are "{L|R}_{bids_region}" (see montage.region_label); MD is thal_mid.
LMD = "L_thal_mid"
RMD = "R_thal_mid"

# How two onsets exactly ``tie_tol_s`` apart are ranked (see _rank_groups).
# "strict" (default): onsets tie only when less than ``tie_tol_s`` apart, so on
# the 0.25 s detection grid a tie means the same detector step.
# "legacy": a new rank opens only when the gap exceeds ``tie_tol_s``; a gap of
# exactly ``tie_tol_s`` then ties or not depending on floating-point rounding.
TIE_RULES = ("strict", "legacy")


def parse_order(x) -> list[frozenset[str]]:
    """Parse an order string into ranked groups: ';' ranks, '/' ties."""
    if pd.isna(x) or not str(x).strip():
        return []
    return [
        frozenset(s.strip() for s in group.split("/") if s.strip())
        for group in str(x).split(";")
        if group.strip()
    ]


def _opt_float(x) -> float | None:
    """Float value, or None when missing/blank."""
    return float(x) if pd.notna(x) else None


@dataclass
class GroundTruth:
    """Per-seizure expert annotations available to a metric as ``truth``.

    Fields fall into two groups:

    **Core** — always present (from the core metadata columns and the channel-map
    JSON, independent of which metrics run): ``seizure_id``, ``patient_id``,
    ``recording_file``, ``seizure_start``, ``seizure_onset_sec``, ``channel_map``.

    **Annotation-derived** — present only when the backing metadata column is
    provided, which is tied to the metrics in use (see
    :func:`required_metadata_columns`): ``thalamic_order`` (and the derived
    ``thalamic_onset`` / ``is_md_involved``) back the order/involvement metrics;
    ``thalamic_onset_timing_s`` backs the timing metric. When their column is
    absent they hold defaults — ``[]`` / ``None`` / ``False`` — which are *not*
    real annotations. A custom metric that reads these should guard for absence
    and return ``float("nan")`` to abstain rather than scoring on a default.
    """

    seizure_id: str
    # Annotation-derived (only meaningful when the metadata column is provided).
    thalamic_order: list[frozenset[str]]
    thalamic_onset_timing_s: float | None
    # Core (always present).
    patient_id: str = ""
    recording_file: str = ""
    seizure_start: datetime | None = None
    # Seizure onset in recording seconds; set by io.iter_seizures from the
    # recording's start datetime. None until then.
    seizure_onset_sec: float | None = None
    channel_map: dict[str, list[str]] = field(default_factory=dict)

    @property
    def thalamic_onset(self) -> frozenset[str] | None:
        """Earliest-recruited thalamic group: the first rank of `thalamic_order`.

        Annotation-derived: ``None`` when ``thalamic_order`` wasn't provided,
        which is indistinguishable from a genuinely empty order.
        """
        return self.thalamic_order[0] if self.thalamic_order else None

    @property
    def is_md_involved(self) -> bool:
        """True if either MD region appears anywhere in `thalamic_order`.

        Annotation-derived: ``False`` when ``thalamic_order`` wasn't provided,
        which is indistinguishable from a real "MD not involved".
        """
        return any(({LMD, RMD} & group) for group in self.thalamic_order)

    @classmethod
    def from_row(
        cls, row: pd.Series, channel_map: dict[str, list[str]] | None = None
    ) -> "GroundTruth":
        def parse_dt(x):
            if pd.isna(x) or not str(x).strip():
                return None
            return datetime.fromisoformat(str(x).strip())

        return cls(
            seizure_id=str(row["seizure_id"]),
            thalamic_order=parse_order(row.get("thalamic_order")),
            thalamic_onset_timing_s=_opt_float(row.get("thalamic_onset_timing_s")),
            patient_id=str(row.get("patient_id", "")),
            recording_file=str(row.get("recording_file", "")),
            seizure_start=parse_dt(row.get("seizure_start_date_time")),
            channel_map=channel_map or {},
        )

    @classmethod
    def from_events_row(
        cls,
        row: pd.Series,
        *,
        patient_id: str,
        recording_file: str,
        channel_map: dict[str, list[str]] | None = None,
    ) -> "GroundTruth":
        """Build ground truth from a BIDS ``events.tsv`` row.

        Onset is the ``seizure_onset_s`` column (seconds from the recording
        start); ``patient_id`` and ``recording_file`` come from the BIDS layout,
        not the row. ``channel_map`` is usually set later, from the montage.
        """
        return cls(
            seizure_id=str(row["seizure_id"]),
            thalamic_order=parse_order(row.get("thalamic_order")),
            thalamic_onset_timing_s=_opt_float(row.get("thalamic_onset_timing_s")),
            patient_id=str(patient_id),
            recording_file=str(recording_file),
            seizure_start=None,
            seizure_onset_sec=float(row["seizure_onset_s"]),
            channel_map=channel_map or {},
        )


class Metric(Protocol):
    """A metric scores a DetectionResult against a GroundTruth. Higher = better."""

    def __call__(self, result: DetectionResult, truth: GroundTruth) -> float: ...


_REGISTRY: dict[str, Metric] = {}


def _probe_inputs() -> tuple[DetectionResult, GroundTruth]:
    """A minimal, well-formed (result, truth) pair to smoke-test a metric."""
    contact = "MTH2-MTH3"
    er_times = np.arange(0.0, 8.0, 0.25)
    result = DetectionResult(
        detections=[Detection(channel=contact, onset_time=2.0,
                              alarm_time=2.5, detection_value=3.0)],
        sfreq=256.0,
        channel_names=[contact],
        er_signals={contact: np.ones_like(er_times)},
        er_times=er_times,
        source_file=Path("probe"),
    )
    truth = GroundTruth(
        seizure_id="probe",
        thalamic_order=[frozenset({LMD})],
        thalamic_onset_timing_s=1.0,
        channel_map={LMD: [contact]},
    )
    return result, truth


def validate_metric(name: str, fn: Metric) -> None:
    """Smoke-test a metric: callable with (result, truth) and returns a number.

    Runs ``fn`` on a probe input and checks the return is a real number (NaN is
    allowed; ``bool`` is rejected). Raises ``TypeError`` if it can't be called
    with the metric signature, or ``ValueError`` if it returns a non-number.
    Used by :func:`register` so a malformed user metric fails loudly at
    registration rather than deep inside a grid sweep.
    """
    result, truth = _probe_inputs()
    try:
        value = fn(result, truth)
    except TypeError as exc:
        raise TypeError(
            f"Metric {name!r} is not callable as metric(result, truth): {exc}"
        ) from exc
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(
            f"Metric {name!r} must return a real number (got "
            f"{type(value).__name__}); return float('nan') to abstain."
        )


def register(name: str) -> Callable[[Metric], Metric]:
    """Decorator: validate a metric and register it under `name`."""
    def decorator(fn: Metric) -> Metric:
        if name in _REGISTRY:
            raise ValueError(f"Metric {name!r} already registered")
        validate_metric(name, fn)
        _REGISTRY[name] = fn
        return fn
    return decorator


def get(name: str) -> Metric:
    if name not in _REGISTRY:
        raise KeyError(f"Unknown metric {name!r}. Available: {sorted(_REGISTRY)}")
    return _REGISTRY[name]


def available() -> list[str]:
    return sorted(_REGISTRY)


# events.tsv columns each built-in metric needs beyond the core
# (seizure_onset_s/seizure_id). Custom metrics are absent here, so they impose no
# extra column requirement.
_METRIC_REQUIRED_COLUMNS: dict[str, tuple[str, ...]] = {
    "thalamic_order_pairwise_agreement": ("thalamic_order",),
    "thalamic_onset_jaccard": ("thalamic_order",),
    "md_involvement_accuracy": ("thalamic_order",),
    "md_order_agreement": ("thalamic_order",),
    "thalamic_onset_timing_within5s": ("thalamic_onset_timing_s",),
}


def required_metadata_columns(metric_names: list[str]) -> set[str]:
    """Metadata columns the given metrics require beyond the core set.

    Order/involvement metrics need ``thalamic_order``; the onset-timing metric
    needs ``thalamic_onset_timing_s``. Unknown (custom) metrics add nothing,
    since their column needs can't be introspected.
    """
    cols: set[str] = set()
    for name in metric_names:
        cols.update(_METRIC_REQUIRED_COLUMNS.get(name, ()))
    return cols


def evaluate(
    result: DetectionResult,
    truth: GroundTruth,
    metric_names: list[str] | None = None,
) -> dict[str, float]:
    """Run metrics; return {name: score}."""
    names = metric_names or available()
    return {n: get(n)(result, truth) for n in names}


def load_plugin(path: Path) -> list[str]:
    """Execute a user file so its @register decorators take effect.

    Each metric is validated by :func:`register` as it is defined. Returns the
    names of the metrics the plugin added to the registry.
    """
    before = set(_REGISTRY)
    spec = importlib.util.spec_from_file_location("user_metrics", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load metrics plugin from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return sorted(set(_REGISTRY) - before)


def _anatomy_to_onset(
    result: DetectionResult, anatomy: str, channel_map: dict[str, list[str]]
) -> float | None:
    contacts = channel_map.get(anatomy, [anatomy])
    times = [d.onset_time for d in result.detections if d.channel in contacts]
    return min(times) if times else None


def _rank_groups(
    with_times: list[tuple[str, float]],
    seizure_onset_sec: float | None,
    tie_tol_s: float,
    tie_rule: str = "strict",
) -> list[list[str]]:
    """Cluster detections (given sorted by onset time) into tied ranks.

    Each detection's latency is taken in minutes from the seizure onset (the
    division is applied per item, before differencing), and a new rank opens when
    a detection's gap from the *first* member of the current group reaches the
    tolerance:

    - ``tie_rule="strict"`` (default): a new rank opens when the gap is
      ``>= tie_tol_s`` (with a 1e-9 relative epsilon), so detections tie only
      when less than ``tie_tol_s`` apart. On the 0.25 s detection grid a tie
      means the same detector step, deterministically.
    - ``tie_rule="legacy"``: a new rank opens when the gap is ``> tie_tol_s``.
      A gap of exactly ``tie_tol_s`` is meant to tie, but in minutes it ties or
      not depending on floating-point rounding.
    """
    if tie_rule not in TIE_RULES:
        raise ValueError(f"tie_rule must be one of {TIE_RULES}, got {tie_rule!r}")
    ref = seizure_onset_sec if seizure_onset_sec is not None else 0.0
    tol_min = tie_tol_s / 60.0
    strict = tie_rule == "strict"
    groups: list[list[str]] = []
    group_start_min: float | None = None
    for item, t in with_times:
        lat_min = (t - ref) / 60.0
        if group_start_min is not None:
            gap = lat_min - group_start_min
            new_rank = gap >= tol_min * (1.0 - 1e-9) if strict else gap > tol_min
        if group_start_min is None or new_rank:
            groups.append([item])
            group_start_min = lat_min
        else:
            groups[-1].append(item)
    return groups


def region_order(
    result: DetectionResult,
    channel_map: dict[str, list[str]],
    seizure_onset_sec: float | None,
    *,
    tie_tol_s: float = 0.25,
    tie_rule: str = "strict",
) -> tuple[str, float | None]:
    """Order regions by their earliest detected onset across bipolar channels.

    Each region's onset is the minimum ``onset_time`` over its mapped bipolar
    channels (see :func:`_anatomy_to_onset`); regions with no detected channel
    are dropped. Regions are then sorted earliest-first and rendered in the same
    format as the ``thalamic_order`` metadata column: ``;``-separated ranks,
    earliest first, with regions whose onsets are tied under ``tie_rule`` (by
    default, less than ``tie_tol_s`` seconds apart; see :func:`_rank_groups`)
    grouped into one ``/``-joined tied rank.

    Returns ``(order_str, first_onset_timing_s)`` where ``first_onset_timing_s``
    is the earliest region's onset latency from the seizure onset
    (``min onset_time - seizure_onset_sec``), matching the latency convention of
    ``thalamic_onset_timing_s``. Both are ``("", None)`` when no region is
    detected. If ``seizure_onset_sec`` is ``None``, the timing is the raw onset.
    """
    with_times: list[tuple[str, float]] = []
    for region in channel_map:
        t = _anatomy_to_onset(result, region, channel_map)
        if t is not None:
            with_times.append((region, t))
    if not with_times:
        return "", None
    with_times.sort(key=lambda kv: kv[1])

    groups = _rank_groups(with_times, seizure_onset_sec, tie_tol_s, tie_rule)
    order_str = ";".join("/".join(sorted(g)) for g in groups)

    first_onset = with_times[0][1]
    timing = first_onset - seizure_onset_sec if seizure_onset_sec is not None else first_onset
    return order_str, timing


def _predicted_rank_map(
    anatomies: list[str],
    result: DetectionResult,
    channel_map: dict[str, list[str]],
    tie_tol_s: float,
    seizure_onset_sec: float | None = None,
    tie_rule: str = "strict",
) -> dict[str, int]:
    """Map detected anatomies to a rank group, clustering tied onsets.

    Uses the same tie clustering as :func:`region_order` (see :func:`_rank_groups`).
    """
    with_times: list[tuple[str, float]] = []
    for a in anatomies:
        t = _anatomy_to_onset(result, a, channel_map)
        if t is not None:
            with_times.append((a, t))
    with_times.sort(key=lambda kv: kv[1])

    groups = _rank_groups(with_times, seizure_onset_sec, tie_tol_s, tie_rule)
    return {a: i for i, g in enumerate(groups) for a in g}


@register("thalamic_order_pairwise_agreement")
def thalamic_order_pairwise_agreement(
    result: DetectionResult,
    truth: GroundTruth,
    *,
    tie_tol_s: float = 0.25,
    tie_rule: str = "strict",
) -> float:
    """Pairwise rank agreement on thalamic structures.

    Tie-aware: ties on either side participate, and a pair agrees only when both
    orders show the same relation (both ascending, both descending, or both tied).
    Predicted-side ties use the same clustering as :func:`region_order`
    (``tie_tol_s``, ``tie_rule``).
    """
    c_rank: dict[str, int] = {
        a: i for i, group in enumerate(truth.thalamic_order) for a in group
    }
    p_rank = _predicted_rank_map(
        list(c_rank), result, truth.channel_map, tie_tol_s,
        seizure_onset_sec=truth.seizure_onset_sec, tie_rule=tie_rule,
    )

    common = sorted(set(c_rank) & set(p_rank))
    if len(common) < 2:
        return float("nan")

    def _sign(x: int) -> int:
        return (x > 0) - (x < 0)

    agree = total = 0
    for i in range(len(common)):
        for j in range(i + 1, len(common)):
            n1, n2 = common[i], common[j]
            c_rel = _sign(c_rank[n1] - c_rank[n2])
            p_rel = _sign(p_rank[n1] - p_rank[n2])
            total += 1
            if c_rel == p_rel:
                agree += 1
    return agree / total if total > 0 else float("nan")


@register("thalamic_onset_jaccard")
def thalamic_onset_jaccard(
    result: DetectionResult,
    truth: GroundTruth,
    *,
    tie_tol_s: float = 0.25,
    tie_rule: str = "strict",
) -> float:
    """Set overlap between the annotated and predicted first-onset groups.

    Compares the annotated first-onset thalamic group (the first rank of
    ``thalamic_order``) with the predicted first-onset group (the earliest
    detected regions, clustered as in :func:`region_order`). This is the first-rank
    overlap, not the full involved set.
    """
    clin_onset = truth.thalamic_onset
    if clin_onset is None:
        return float("nan")
    ranks = _predicted_rank_map(
        list(truth.channel_map), result, truth.channel_map, tie_tol_s,
        seizure_onset_sec=truth.seizure_onset_sec, tie_rule=tie_rule,
    )
    pred_first = {a for a, r in ranks.items() if r == 0}
    clin = set(clin_onset)
    union = clin | pred_first
    if not union:
        return 1.0  # both empty: no first-onset involvement, nothing detected
    return len(clin & pred_first) / len(union)


@register("thalamic_onset_timing_within5s")
def thalamic_onset_timing_within5s(
    result: DetectionResult, truth: GroundTruth, *, tolerance: float = 5.0
) -> float:
    """Earliest detected thalamic onset within `tolerance` s of the annotation.

    Compares the earliest detected onset latency (the first recruited channel,
    relative to the seizure onset) to the annotated thalamic-onset latency
    ``thalamic_onset_timing_s``. This is region-agnostic — it does not require the
    annotated first region to be the one detected (``|earliest detected latency -
    annotated onset latency| <= tolerance``).
    """
    if truth.thalamic_onset_timing_s is None or truth.seizure_onset_sec is None:
        return float("nan")
    if not result.detections:
        return float("nan")

    earliest_latency = (
        min(d.onset_time for d in result.detections) - truth.seizure_onset_sec
    )
    return float(abs(earliest_latency - truth.thalamic_onset_timing_s) <= tolerance)


@register("md_involvement_accuracy")
def md_involvement_accuracy(
    result: DetectionResult, truth: GroundTruth
) -> float:
    """Did the algorithm correctly flag MD (either side) as involved?"""
    md_contacts = (
        truth.channel_map.get(LMD, []) + truth.channel_map.get(RMD, [])
    )
    detected_md = any(d.channel in md_contacts for d in result.detections)
    return float(detected_md == truth.is_md_involved)


@register("md_order_agreement")
def md_order_agreement(
    result: DetectionResult,
    truth: GroundTruth,
    *,
    tie_tol_s: float = 0.25,
    tie_rule: str = "strict",
) -> float:
    """Pairwise order + involvement agreement for the (LMD, RMD) pair.

    Each side is reduced to one of six mutually exclusive states from the ranks
    of LMD and RMD:
        'neither'  : neither MD recruited
        'L_only'   : only LMD recruited
        'R_only'   : only RMD recruited
        'L_first'  : both recruited, LMD at an earlier rank than RMD
        'R_first'  : both recruited, RMD at an earlier rank than LMD
        'tied'     : both recruited, same rank group (simultaneous)

    Scoring:
        1.0 — states match.
        0.5 — partial credit for:
              (a) bilateral vs unilateral when both agree MD is involved,
              (b) tied vs sequential within bilateral,
              (c) opposite direction within bilateral sequential.
        0.0 — otherwise (including 'neither' vs anything involved, L_only vs R_only).

    Predicted-side 'tied' means LMD and RMD fall in the same rank group of the
    predicted thalamic order (clustered as in :func:`region_order`, over the
    regions in ``truth.channel_map``). Under the default ``tie_rule="strict"``
    on the 0.25 s detection grid, that is the same detector step.
    """
    order = truth.thalamic_order
    l_clin = next((i for i, g in enumerate(order) if LMD in g), None)
    r_clin = next((i for i, g in enumerate(order) if RMD in g), None)

    p_rank = _predicted_rank_map(
        list(truth.channel_map), result, truth.channel_map, tie_tol_s,
        seizure_onset_sec=truth.seizure_onset_sec, tie_rule=tie_rule,
    )
    l_pred = p_rank.get(LMD)
    r_pred = p_rank.get(RMD)

    def _state(lhs, rhs, tied):
        if lhs is None and rhs is None:
            return "neither"
        if rhs is None:
            return "L_only"
        if lhs is None:
            return "R_only"
        if tied(lhs, rhs):
            return "tied"
        return "L_first" if lhs < rhs else "R_first"

    sa = _state(l_clin, r_clin, lambda a, b: a == b)
    sb = _state(l_pred, r_pred, lambda a, b: a == b)

    if sa == sb:
        return 1.0

    BILAT = {"L_first", "R_first", "tied"}
    UNILAT = {"L_only", "R_only"}
    SEQ = {"L_first", "R_first"}
    pair = {sa, sb}

    # (a) bilateral <-> unilateral (both agree MD involved)
    if (sa in UNILAT and sb in BILAT) or (sb in UNILAT and sa in BILAT):
        return 0.5
    # (b) simultaneous <-> sequential within bilateral
    if "tied" in pair and (pair & SEQ):
        return 0.5
    # (c) L_first <-> R_first (bilateral sequential, opposite direction)
    if pair == SEQ:
        return 0.5

    return 0.0
