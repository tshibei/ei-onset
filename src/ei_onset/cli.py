"""Command-line interface: `ei-onset tune`.

Tuning is the only workflow: it sweeps detector parameters per seizure across a
BIDS dataset, picks the best parameters, and writes the detection + EI tables
computed at those best parameters.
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
    dataset: Path = typer.Argument(
        ..., exists=True, file_okay=False,
        help="BIDS dataset directory (sub-*/ieeg/*_events.tsv).",
    ),
    grid: list[str] = typer.Option(
        ...,
        help="Detector parameter to sweep, as KEY=v1,v2,...; pass once per "
             "parameter. Keys are 'threshold' (the Page-Hinkley alarm threshold) "
             "and 'bias' (the CUSUM drift); detection runs at every combination "
             "of the listed values. "
             "Example: --grid threshold=0.03,0.1,0.3,1.0 --grid bias=0.01",
    ),
    metric: list[str] = typer.Option(
        ..., help="Clinician metric to optimize; pass once per metric."
    ),
    metrics_file: Path | None = typer.Option(None),
    subject: list[str] | None = typer.Option(
        None,
        help="Restrict to these subjects (comma-separated or repeated), e.g. "
             "sub-01,sub-02 or sub-01. Default: all subjects in the dataset.",
    ),
    region_prefix: str = typer.Option("thal"),
    output_dir: Path | None = typer.Option(
        None, "-o", "--output-dir",
        help="Directory for outputs (default: <dataset>/results).",
    ),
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
    """Tune detector parameters per seizure against a BIDS dataset.

    Seizures are discovered from ``sub-*/ieeg/*_events.tsv`` under ``dataset``;
    external recordings are resolved via each patient's ``scans.tsv`` and the
    ``RECORDINGS_ROOT`` environment variable.

    Writes into the output directory (``--output-dir``, default
    ``<dataset>/results``): the full-grid ``tuning.csv``, ``best_params.csv``,
    ``onsets.csv`` (per-channel detection + EI at the best params), and
    ``order.csv`` (per-seizure region order by earliest onset).
    """
    if metrics_file is not None:
        evaluation.load_plugin(metrics_file)

    param_grid = _parse_grid(grid)
    param_cols = list(param_grid)
    # Comma-separated and/or repeated --subject -> a flat list (None = all).
    subjects = (
        [s.strip() for spec in subject for s in spec.split(",") if s.strip()]
        or None
    ) if subject else None
    out_dir = output_dir if output_dir is not None else dataset / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    # The region order/timing mirror the thalamic_* event columns when the
    # run is thalamus-focused (the default region prefix).
    is_thalamic = bool(region_prefix) and region_prefix.lower().startswith("thal")

    def _seizures():
        # Convert structural input errors (bad events/electrodes schema) into a
        # clean CLI message; per-seizure issues already warn-and-skip.
        try:
            yield from io_mod.iter_seizures(
                dataset, subjects=subjects,
                region_prefix=region_prefix or None, metric_names=metric,
            )
        except ValueError as exc:
            typer.echo(f"Error: {exc}", err=True)
            raise typer.Exit(1) from exc

    grid_rows, best_rows, detection_rows, order_rows = [], [], [], []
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

        # Region order: earliest onset per region (min over its bipolar channels).
        order_str, onset_timing = evaluation.region_order(
            result, truth.channel_map, onset_sec
        )
        order_row = {
            "patient_id": truth.patient_id,
            "seizure_id": truth.seizure_id,
            "seizure_onset_s": truth.seizure_onset_sec,
            "order": order_str,
            "onset_timing_s": onset_timing,
        }
        if is_thalamic:
            order_row["thalamic_order"] = order_str
            order_row["thalamic_onset_timing_s"] = onset_timing
        order_rows.append(order_row)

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

    if not grid_rows:
        typer.echo(
            "Error: no seizures to tune. Check the dataset path and --subject.",
            err=True,
        )
        raise typer.Exit(1)

    combined = pd.concat(grid_rows, ignore_index=True)
    tuning_path = out_dir / "tuning.csv"
    combined.to_csv(tuning_path, index=False)
    typer.echo(f"Wrote {len(combined)} grid rows to {tuning_path}")

    if best_rows:
        pd.DataFrame(best_rows).to_csv(out_dir / "best_params.csv", index=False)
        det_df = pd.concat(detection_rows, ignore_index=True)
        det_df.to_csv(out_dir / "onsets.csv", index=False)
        pd.DataFrame(order_rows).to_csv(out_dir / "order.csv", index=False)
        typer.echo(
            f"Wrote {len(best_rows)} best-param rows to {out_dir / 'best_params.csv'}\n"
            f"Wrote {len(det_df)} onset rows to {out_dir / 'onsets.csv'}\n"
            f"Wrote {len(order_rows)} order rows to {out_dir / 'order.csv'}"
        )
    else:
        typer.echo("No best params (every seizure had all-NaN metrics).", err=True)


if __name__ == "__main__":
    app()
