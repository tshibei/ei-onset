"""Clinician-metric scorers and the metric registry."""

import importlib.util
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import pandas as pd

from .bartolomei import DetectionResult


@dataclass
class GroundTruth:
    """Per-seizure expert annotations."""

    seizure_id: str
    thalamic_order: list[frozenset[str]]
    thalamic_onset: str | frozenset[str] | None
    thalamic_onset_timing_s: float | None
    channel_map: dict[str, list[str]] = field(default_factory=dict)

    @property
    def is_md_involved(self) -> bool:
        """True if LMD or RMD appears anywhere in `thalamic_order`."""
        return any(({"LMD", "RMD"} & group) for group in self.thalamic_order)

    @classmethod
    def from_row(
        cls, row: pd.Series, channel_map: dict[str, list[str]] | None = None
    ) -> "GroundTruth":
        def parse_order(x):
            """Split ';' between ranks and '/' within a tie group."""
            if pd.isna(x) or not str(x).strip():
                return []
            return [
                frozenset(s.strip() for s in group.split("/") if s.strip())
                for group in str(x).split(";")
                if group.strip()
            ]

        def parse_onset(x):
            """Parse a single anatomy or a '/'-delimited tied group."""
            if pd.isna(x) or not str(x).strip():
                return None
            s = str(x).strip()
            if "/" in s:
                return frozenset(p.strip() for p in s.split("/") if p.strip())
            return s

        return cls(
            seizure_id=str(row["seizure_id"]),
            thalamic_order=parse_order(row.get("thalamic_order")),
            thalamic_onset=parse_onset(row.get("thalamic_onset")),
            thalamic_onset_timing_s=(
                float(row["thalamic_onset_timing_s"])
                if pd.notna(row.get("thalamic_onset_timing_s"))
                else None
            ),
            channel_map=channel_map or {},
        )


class Metric(Protocol):
    """A metric scores a DetectionResult against a GroundTruth. Higher = better."""

    def __call__(self, result: DetectionResult, truth: GroundTruth) -> float: ...


_REGISTRY: dict[str, Metric] = {}


def register(name: str) -> Callable[[Metric], Metric]:
    """Decorator: register a metric under `name`."""
    def decorator(fn: Metric) -> Metric:
        if name in _REGISTRY:
            raise ValueError(f"Metric {name!r} already registered")
        _REGISTRY[name] = fn
        return fn
    return decorator


def get(name: str) -> Metric:
    if name not in _REGISTRY:
        raise KeyError(f"Unknown metric {name!r}. Available: {sorted(_REGISTRY)}")
    return _REGISTRY[name]


def available() -> list[str]:
    return sorted(_REGISTRY)


def evaluate(
    result: DetectionResult,
    truth: GroundTruth,
    metric_names: list[str] | None = None,
) -> dict[str, float]:
    """Run metrics; return {name: score}."""
    names = metric_names or available()
    return {n: get(n)(result, truth) for n in names}


def load_plugin(path: Path) -> None:
    """Execute a user file so its @register decorators take effect."""
    spec = importlib.util.spec_from_file_location("user_metrics", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load metrics plugin from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)


def _anatomy_to_onset(
    result: DetectionResult, anatomy: str, channel_map: dict[str, list[str]]
) -> float | None:
    contacts = channel_map.get(anatomy, [anatomy])
    times = [d.onset_time for d in result.detections if d.channel in contacts]
    return min(times) if times else None


def _predicted_rank_map(
    anatomies: list[str],
    result: DetectionResult,
    channel_map: dict[str, list[str]],
    tie_tol_s: float,
) -> dict[str, int]:
    """Map detected anatomies to a rank group, clustering onsets within tie_tol_s."""
    with_times: list[tuple[str, float]] = []
    for a in anatomies:
        t = _anatomy_to_onset(result, a, channel_map)
        if t is not None:
            with_times.append((a, t))
    with_times.sort(key=lambda kv: kv[1])

    ranks: dict[str, int] = {}
    group_idx = 0
    prev_t: float | None = None
    for a, t in with_times:
        if prev_t is not None and t - prev_t > tie_tol_s:
            group_idx += 1
        ranks[a] = group_idx
        prev_t = t
    return ranks


@register("thalamic_order_pairwise_agreement")
def thalamic_order_pairwise_agreement(
    result: DetectionResult, truth: GroundTruth, *, tie_tol_s: float = 0.25
) -> float:
    """Pairwise rank agreement on thalamic structures.

    Tie-aware: ties on either side participate, and a pair agrees only when both
    orders show the same relation (both ascending, both descending, or both tied).
    Predicted-side ties cluster onsets within `tie_tol_s` seconds.
    """
    c_rank: dict[str, int] = {
        a: i for i, group in enumerate(truth.thalamic_order) for a in group
    }
    p_rank = _predicted_rank_map(
        list(c_rank), result, truth.channel_map, tie_tol_s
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
    result: DetectionResult, truth: GroundTruth
) -> float:
    """Set overlap between thalamic structures truly involved and detected."""
    truth_set: set[str] = set().union(*truth.thalamic_order)
    universe = set(truth.channel_map) if truth.channel_map else truth_set
    detected_set = {
        a for a in universe
        if _anatomy_to_onset(result, a, truth.channel_map) is not None
    }
    union = detected_set | truth_set
    if not union:
        return 1.0  # both empty: no involvement, nothing detected
    return len(detected_set & truth_set) / len(union)


@register("thalamic_onset_timing_within5s")
def thalamic_onset_timing_within5s(
    result: DetectionResult, truth: GroundTruth, *, tolerance: float = 5.0
) -> float:
    """First thalamic onset within `tolerance` seconds of ground truth.

    If `truth.thalamic_onset` is a tied group (frozenset), the predicted thalamic
    onset is the earliest detected onset across any anatomy in the group.
    """
    if truth.thalamic_onset is None or truth.thalamic_onset_timing_s is None:
        return float("nan")
    if not result.detections:
        return float("nan")

    seizure_onset = min(d.onset_time for d in result.detections)
    onset_targets = (
        [truth.thalamic_onset]
        if isinstance(truth.thalamic_onset, str)
        else list(truth.thalamic_onset)
    )
    candidates = [
        _anatomy_to_onset(result, a, truth.channel_map) for a in onset_targets
    ]
    candidates = [t for t in candidates if t is not None]
    if not candidates:
        return 0.0
    detected_thalamic = min(candidates)

    relative = detected_thalamic - seizure_onset
    return float(abs(relative - truth.thalamic_onset_timing_s) <= tolerance)


@register("md_involvement_accuracy")
def md_involvement_accuracy(
    result: DetectionResult, truth: GroundTruth
) -> float:
    """Did the algorithm correctly flag MD (either side) as involved?"""
    md_contacts = (
        truth.channel_map.get("LMD", []) + truth.channel_map.get("RMD", [])
    )
    detected_md = any(d.channel in md_contacts for d in result.detections)
    return float(detected_md == truth.is_md_involved)


@register("md_order_agreement")
def md_order_agreement(
    result: DetectionResult, truth: GroundTruth, *, tie_tol_s: float = 0.25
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

    Predicted-side 'tied' means |LMD onset - RMD onset| <= `tie_tol_s` seconds.
    """
    order = truth.thalamic_order
    l_clin = next((i for i, g in enumerate(order) if "LMD" in g), None)
    r_clin = next((i for i, g in enumerate(order) if "RMD" in g), None)

    l_pred = _anatomy_to_onset(result, "LMD", truth.channel_map)
    r_pred = _anatomy_to_onset(result, "RMD", truth.channel_map)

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
    sb = _state(l_pred, r_pred, lambda a, b: abs(a - b) <= tie_tol_s)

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
