"""Command-line interface: `ei-onset run` and `ei-onset tune`."""

from pathlib import Path

import typer

from . import bartolomei, evaluation, montage, tuning, visualization

app = typer.Typer(
    add_completion=False,
    help="Rapid-discharge onset detection for intracranial EEG.",
)


@app.command()
def run(
    recording: Path = typer.Argument(..., exists=True, readable=True),
    output: Path = typer.Option(Path("onsets.csv"), "-o", "--output"),
    threshold: float = typer.Option(20.0, "--threshold"),
    bias: float = typer.Option(0.1, "--bias"),
    window: float = typer.Option(1.0, "--window"),
    channels: str | None = typer.Option(None, "--channels"),
    electrodes: Path | None = typer.Option(
        None, "--electrodes", exists=True, readable=True,
        help="BIDS electrodes.tsv; if given, detect on its bipolar montage.",
    ),
    region_prefix: str = typer.Option("thal", "--region-prefix"),
    plot: bool = typer.Option(False, "--plot"),
    report: Path | None = typer.Option(None, "--report"),
    verbose: bool = typer.Option(False, "-v", "--verbose"),
) -> None:
    """Run onset detection on a single recording and write a CSV."""
    picks = channels.split(",") if channels else None

    if verbose:
        typer.echo(f"Loading {recording}...")
    raw = bartolomei.load_recording(recording)

    if electrodes is not None:
        if picks is not None:
            typer.echo(
                "Warning: --channels is ignored when --electrodes is given "
                "(the montage selects the channels).",
                err=True,
            )
        if verbose:
            typer.echo(f"Applying bipolar montage from {electrodes}...")
        raw = montage.montage_recording(
            raw, electrodes, region_prefix=region_prefix or None
        )
        picks = None  # montage already selected the channels

    if verbose:
        typer.echo(f"Detecting (threshold={threshold}, bias={bias})...")
    result = bartolomei.detect_onsets(
        raw, threshold=threshold, bias=bias, window_sec=window, picks=picks,
    )

    df = result.to_dataframe()
    if not df.empty:
        earliest = min(d.onset_time for d in result.detections)  # N_0
        df["raw_ei"] = [
            bartolomei.compute_EI(
                result.er_signals[d.channel], result.er_times,
                d.onset_time, earliest,
            )
            for d in result.detections
        ]
        max_ei = df["raw_ei"].max()
        df["normalized_ei"] = df["raw_ei"] / max_ei if max_ei > 0 else 0.0
        # Flag channels whose 5s EI summation window runs past the recording's
        # last ER sample: raw_ei is then summed over fewer samples and biased low.
        recording_end = float(result.er_times[-1]) if len(result.er_times) else 0.0
        df["ei_window_truncated"] = [
            d.onset_time + bartolomei.EI_SUMMATION_SEC > recording_end
            for d in result.detections
        ]

    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False)
    typer.echo(f"Wrote {len(result.detections)} detections to {output}")

    if plot:
        fig_path = output.with_suffix(".png")
        visualization.plot_traces_with_detections(raw, result).savefig(
            fig_path, dpi=150, bbox_inches="tight"
        )
        typer.echo(f"Wrote diagnostic plot to {fig_path}")

    if report:
        from . import report as report_mod
        report_mod.build(raw, result, output_path=report)
        typer.echo(f"Wrote HTML report to {report}")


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
    primary: str | None = typer.Option(None, "--primary"),
    bids_root: Path | None = typer.Option(
        None, "--bids-root", exists=True,
        help="BIDS root; if given, detect on each patient's bipolar montage.",
    ),
    region_prefix: str = typer.Option("thal", "--region-prefix"),
    output: Path = typer.Option(Path("tuning.csv"), "-o", "--output"),
    best_output: Path | None = typer.Option(
        None, "--best-output",
        help="Best-params-per-seizure CSV (default: best_params.csv beside -o).",
    ),
) -> None:
    """Tune parameters per seizure against a metadata CSV of ground truth."""
    import pandas as pd

    from . import io as io_mod

    if metrics_file is not None:
        evaluation.load_plugin(metrics_file)

    param_grid = _parse_grid(grid)
    param_cols = list(param_grid)
    all_rows = []
    best_rows = []
    for raw, truth in io_mod.iter_seizures(
        metadata, channel_map, recordings_root,
        bids_root=bids_root, region_prefix=region_prefix or None,
    ):
        df = tuning.grid_search(
            raw, truth, param_grid, metric, primary_metric=primary,
        )
        ranked = tuning.rank_aggregate(df, metric, param_cols=param_cols)
        ranked.insert(0, "seizure_id", truth.seizure_id)
        all_rows.append(ranked)

        best = tuning.best_params(ranked, param_cols, metric)
        if best is None:
            typer.echo(
                f"  WARNING: every metric was NaN for seizure "
                f"{truth.seizure_id}; no best params selected.",
                err=True,
            )
        else:
            best_rows.append({"seizure_id": truth.seizure_id, **best})

    combined = pd.concat(all_rows, ignore_index=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(output, index=False)

    typer.echo(f"Wrote {len(combined)} rows to {output}")
    if best_rows:
        best_path = best_output or output.with_name("best_params.csv")
        best_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(best_rows).to_csv(best_path, index=False)
        typer.echo(f"Wrote {len(best_rows)} best-param rows to {best_path}")
    else:
        typer.echo("No best-param rows (every seizure had all-NaN metrics).", err=True)


if __name__ == "__main__":
    app()
