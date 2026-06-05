"""Bundle plots into a single self-contained HTML report."""

from __future__ import annotations

import base64
import io
from pathlib import Path

from . import visualization as viz
from .bartolomei import DetectionResult


def _fig_to_data_uri(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight")
    buf.seek(0)
    return "data:image/png;base64," + base64.b64encode(buf.read()).decode()


def build(
    raw, result: DetectionResult, output_path: Path, *, title: str | None = None
) -> None:
    """Write a self-contained HTML report."""
    heading = title or f"ei-onset: {result.source_file.name}"
    parts: list[str] = [
        "<html><head><meta charset='utf-8'>",
        "<title>ei-onset report</title>",
        "<style>body{font-family:sans-serif;max-width:1100px;margin:2em auto;}"
        "img{max-width:100%;}h2{border-bottom:1px solid #ccc;}</style>",
        "</head><body>",
        f"<h1>{heading}</h1>",
        f"<p>{len(result.detections)} channels with detections.</p>",
        "<h2>Traces</h2>",
        f"<img src='{_fig_to_data_uri(viz.plot_traces_with_detections(raw, result))}'/>",
        "<h2>Propagation</h2>",
        f"<img src='{_fig_to_data_uri(viz.plot_propagation(result))}'/>",
        "<h2>Per-channel ER signals</h2>",
    ]
    for d in result.detections:
        parts.append(f"<h3>{d.channel}</h3>")
        parts.append(
            f"<img src='{_fig_to_data_uri(viz.plot_er_signal(result, d.channel))}'/>"
        )
    parts.append("</body></html>")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(parts))
