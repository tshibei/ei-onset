"""Command-line interface: `ei-onset tune`.

Tuning is the only workflow: it sweeps detector parameters per seizure against a
metadata CSV of ground truth, picks the best parameters, and emits the detection
+ EI table computed at those best parameters.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import typer

from . import bartolomei, evaluation, tuning, visualization
from . import io as io_mod
from . import report as report_mod

app = typer.Typer(
    add_completion=False,
    help="Rapid-discharge onset detection for intracranial EEG (tune workflow).",
)


@app.callback()
def _main() -> None:
    """Keep `tune` as an explicit subcommand even though it's the only one."""


def _parse_grid(values: list[str]) -> dict[str, list]:
    grid: dict[str, list] = {}
    for spec in values:
        if "=" not in spec:
            raise typer.BadParameter(f"--grid expects key=v1,v2,...; got {spec!r}")
        key, vals = spec.split("=", 1)
        grid[key.strip()] = [float(v) for v in vals.split(",") if v.strip()]
    return grid


@app.command()
def tune(
    metadata: Path = typer.Argument(..., exists=True, readable=True),
    channel_map: Path = typer.Option(..., "--channel-map", exists=True),
    recordings_root: Path = typer.Option(Path("."), "--recordings-root"),
    grid: list[str] = typer.Option(..., "--grid", help="key=v1,v2,..."),
    metric: list[str] = typer.Option(..., "--metric"),
    metrics_file: Path | None = typer.Option(None, "--metrics-file"),
    bids_root: Path | None = typer.Option(
        None, "--bids-root", exists=True,
        help="BIDS root; if given, detect on each patient's bipolar montage.",
    ),
    region_prefix: str = typer.Option("thal", "--region-prefix"),
    output: Path = typer.Option(Path("tuning.csv"), "-o", "--output"),
    plot: bool = typer.Option(
        False, "--plot", help="Write onsets_<patient>_<seizure>.png per seizure."
    ),
    report: bool = typer.Option(
        False, "--report", help="Write report_<patient>_<seizure>.html per seizure."
    ),
    grid_diagnostic: bool = typer.Option(
        False, "--grid-diagnostic",
        help="Write cusum_<patient>_<seizure>.png CUSUM diagnostic per seizure.",
    ),
) -> None:
    """Tune parameters per seizure against a metadata CSV of ground truth.

    Writes (beside -o): the full-grid ``tuning.csv``, ``best_params.csv``, and
    ``detections.csv`` (per-channel detection + EI at the best params).
    """
    if metrics_file is not None:
        evaluation.load_plugin(metrics_file)

    param_grid = _parse_grid(grid)
    param_cols = list(param_grid)
    out_dir = output.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    def _seizures():
        # Convert structural input errors (bad metadata/JSON/electrodes schema)
        # into a clean CLI message; per-seizure issues already warn-and-skip.
        try:
            yield from io_mod.iter_seizures(
                metadata, channel_map, recordings_root,
                bids_root=bids_root, region_prefix=region_prefix or None,
                metric_names=metric,
            )
        except ValueError as exc:
            typer.echo(f"Error: {exc}", err=True)
            raise typer.Exit(1) from exc

    grid_rows, best_rows, detection_rows = [], [], []
    for raw, truth in _seizures():
        onset_sec = truth.seizure_onset_sec
        ranked = tuning.rank_aggregate(
            tuning.grid_search(
                raw, truth, param_grid, metric, start_sec=onset_sec,
            ),
            metric, param_cols=param_cols,
        )
        ranked.insert(0, "seizure_id", truth.seizure_id)
        ranked.insert(0, "patient_id", truth.patient_id)
        grid_rows.append(ranked)

        best = tuning.best_params(ranked, param_cols, metric)
        if best is None:
            typer.echo(
                f"  WARNING: every metric was NaN for seizure "
                f"{truth.seizure_id}; skipping detection output.",
                err=True,
            )
            continue
        best_rows.append(
            {"patient_id": truth.patient_id, "seizure_id": truth.seizure_id, **best}
        )

        # Re-detect at the best params and build the detection + EI table.
        result = bartolomei.detect_onsets(
            raw, start_sec=onset_sec, **{k: best[k] for k in param_cols}
        )
        det = bartolomei.ei_dataframe(result, onset_sec)
        det.insert(0, "recording_file", truth.recording_file)
        det.insert(0, "seizure_id", truth.seizure_id)
        det.insert(0, "patient_id", truth.patient_id)
        detection_rows.append(det)

        tag = f"{truth.patient_id}_{truth.seizure_id}"
        title = f"{truth.patient_id} seizure {truth.seizure_id}"
        if plot:
            fig = visualization.plot_traces_with_detections(raw, result, title=title)
            fig.savefig(out_dir / f"onsets_{tag}.png", dpi=150, bbox_inches="tight")
            plt.close(fig)
        if report:
            report_mod.build(
                raw, result, out_dir / f"report_{tag}.html", title=title
            )
        if grid_diagnostic:
            fig = visualization.plot_cusum_diagnostic(
                result,
                biases=param_grid.get("bias", []),
                thresholds=param_grid.get("threshold", []),
                seizure_onset_sec=onset_sec,
                patient_id=truth.patient_id,
                seizure_id=truth.seizure_id,
            )
            fig.savefig(out_dir / f"cusum_{tag}.png", dpi=130, bbox_inches="tight")
            plt.close(fig)

    combined = pd.concat(grid_rows, ignore_index=True)
    combined.to_csv(output, index=False)
    typer.echo(f"Wrote {len(combined)} grid rows to {output}")

    if best_rows:
        pd.DataFrame(best_rows).to_csv(out_dir / "best_params.csv", index=False)
        det_df = pd.concat(detection_rows, ignore_index=True)
        det_df.to_csv(out_dir / "detections.csv", index=False)
        typer.echo(
            f"Wrote {len(best_rows)} best-param rows to {out_dir / 'best_params.csv'}; "
            f"{len(det_df)} detection rows to {out_dir / 'detections.csv'}"
        )
    else:
        typer.echo("No best params (every seizure had all-NaN metrics).", err=True)


if __name__ == "__main__":
    app()
