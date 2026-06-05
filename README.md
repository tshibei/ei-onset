# Seizure Onset Detector with Epileptogenicity Index

[![Tests](https://github.com/tshibei/ei-onset/actions/workflows/tests.yml/badge.svg)](https://github.com/tshibei/ei-onset/actions/workflows/tests.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Automated seizure onset detection on intracranial EEG, combining Page-Hinkley CUSUM change-point detection with multi-objective hyperparameter tuning against clinician annotations.

## Overview

This package implements the Bartolomei et al. (2008) epileptogenicity index pipeline, with a multi-objective hyperparameter tuning procedure for adapting the method to new datasets:

**Bartolomei et al. (2008) method (reimplemented):**
1. **Energy ratio feature** — sliding-window high-band/low-band power ratio (12.4–97 Hz / 3.5–12.4 Hz)
2. **Page-Hinkley CUSUM detector** — change-point detection on the energy ratio
3. **Epileptogenicity Index (EI)** — per-channel scoring by recruitment timing and high-frequency energy

**This work's contribution:**   
4. **Multi-objective hyperparameter tuning** — mean-rank aggregation (Borda-equivalent) across five clinician-derived evaluation metrics (recruitment order, onset channel correctness, thalamic involvement, onset timing within $\pm$ 5s, and MD order)

This code accompanies [Paper Title], [Venue/Year]. See the module docstrings in `src/ei_onset/` for the mathematical details.

## Installation

This project uses [`uv`](https://docs.astral.sh/uv/) for environment and dependency management. Install uv first ([instructions](https://docs.astral.sh/uv/getting-started/installation/)), then:

```bash
git clone https://github.com/tshibei/ei-onset.git
cd ei-onset
uv sync
```

`uv sync` creates a `.venv/`, installs all locked dependencies (including the `dev` group: pytest, ruff, mypy, pre-commit), and pins Python 3.11 from `.python-version`.

Run project commands either by prefixing `uv run` (e.g. `uv run pytest`, `uv run ei-onset ...`), or by activating the environment once so the `ei-onset` CLI is on your `PATH`:

```bash
source .venv/bin/activate   # then `ei-onset`, `pytest`, etc. work directly
```

To install runtime-only (no dev tools):

```bash
uv sync --no-group dev
```

## Quick start

**Tuning is the only workflow** — detection parameters are always chosen by
sweeping a grid against clinician annotations and picking the best per seizure
(there is no fixed single-parameter "run"). Detection is searched from the
annotated seizure onset onward, and the Epileptogenicity Index measures latency
from that onset.

Inputs (BIDS): an iEEG `.edf`, a BIDS `*_electrodes.tsv`, a metadata CSV, and a
channel-map JSON.

**Metadata CSV** — one row per seizure:

| column | meaning |
|---|---|
| `seizure_id` | seizure identifier |
| `patient_id` | matches `sub-<patient_id>_electrodes.tsv` |
| `recording_file` | the `.edf` (under `--recordings-root`) |
| `thalamic_order` | recruitment order; `;` between ranks, `/` within a tie (e.g. `LPLV;LANT;LMD`). The thalamic onset is the first rank. |
| `thalamic_onset_timing_s` | annotated thalamic-onset latency (s) for the timing metric |
| `seizure_start_date_time` | seizure onset, ISO 8601 — placed on the recording via the EDF start time |

**Channel-map JSON** — `{patient_id: {anatomy: [bipolar contacts]}}`, e.g.
`{"S1": {"LMD": ["MTH2-MTH3", "MTH3-MTH4"], "LPLV": ["PTH1-PTH2"]}}`.

Run it from the command line (prefix `uv run`, or activate `.venv` first — see Installation):

```bash
uv run ei-onset tune metadata.csv --channel-map channel_map.json \
    --recordings-root . --bids-root . \
    --grid threshold=0.03,0.1,0.3,1.0 --grid bias=0.01 \
    --metric thalamic_order_pairwise_agreement \
    --metric thalamic_onset_jaccard \
    --metric thalamic_onset_timing_within5s \
    --metric md_involvement_accuracy \
    --metric md_order_agreement \
    --plot --grid-diagnostic
```

This writes `tuning.csv` (full grid), `best_params.csv` (best params per seizure),
and `detections.csv` (per-channel detection + EI at the best params), plus
optional `onsets_<patient>_<seizure>.png` and `cusum_<patient>_<seizure>.png`.

See [`examples/tutorial.ipynb`](examples/tutorial.ipynb) for an end-to-end
walkthrough and [`examples/`](examples/) for runnable scripts.

## Method

### Montage
Optional notch filter of specified Hz can be implemented (default=none). After filtering, bipolar montage within region, excluding resulting channels that cross both hemispheres, are generated. 

### Feature: energy ratio

Sliding-window ratio of high-band (12.4–97 Hz) to low-band (3.5–12.4 Hz) power, computed from a single periodogram per 1 s window. The ratio rises sharply at seizure onset due to the well-documented shift toward high-frequency activity.

### Detector: Page-Hinkley CUSUM

The cumulative statistic is

$$U_N = \sum_{n=1}^{N} \left(ER[n] - \overline{ER}_{n} - \nu\right), \quad \overline{ER}_{n} = \frac{1}{n}\sum_{k=1}^{n} ER[k]$$

The null hypothesis is rejected when $(U_N - u_N) > \lambda$, where $u_N = \min(U_n,\; n=1 \ldots N)$, and the onset is the argmin of $U$ before the alarm. The CUSUM is searched **from the annotated seizure onset onward**, so detections are post-onset by construction; the detector fires once per channel.

### Epileptogenicity Index

Per Bartolomei et al. (2008):

$$EI_i = \frac{1}{N_{di} - N_0 + \tau} \cdot \sum_{n=N_{di}}^{N_{di} + H} ER_i[n]$$

where $N_{di}$ is the detection time on channel $i$, $N_0$ is the annotated seizure onset (from `seizure_start_date_time`), $\tau$ guards against division by zero, and $H$ is the energy summation window in seconds. A channel detected before the seizure onset is not engaged (EI is NaN). Channels recruited earlier with stronger high-frequency energy score higher. Following the values in the cited paper, $\tau$ is defined as 1, and $H$ is defined as five seconds. 

### Hyperparameter tuning via rank aggregation

The detector's swept parameters are the drift `bias` (ν) and `threshold` (λ). Rather than optimizing a single scalar metric, we evaluate each candidate configuration against five clinician-derived metrics per seizure:

1. **Recruitment order** — pairwise agreement between annotated and detector-determined channel recruitment order
2. **Onset correctness** — does the predicted earliest channel(s) match the annotated first channel(s)?
3. **MD involvement** — does the involvement set match the annotated yes/no for MD thalamus recruitment?
4. **Onset timing** — is the predicted thalamic site onset within 5 seconds of the annotated onset?
5. **MD order** — pairwise order + involvement agreement for the (LMD, RMD) pair (which MD side first, or simultaneous), with partial credit for near-misses

Candidates are ranked within each metric per seizure (ties share the average rank), then ranks are averaged across metrics, skipping any metric that is NaN for a candidate. The configuration with the lowest mean rank wins per seizure. This linear mean-rank aggregation is equivalent to a Borda count when every metric scores every candidate without ties. Aggregation is per-seizure; there is no cross-seizure roll-up.

The parameter sweep includes:  
- ν ∈ [0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
- λ ∈ [0.03, 0.1, 0.3, 1.0, 3.0, 10.0]

## Custom metrics

The five metrics above are the built-ins, but tuning takes **any** metric you
register, so you can add criteria specific to your study. A metric is a callable

```python
def my_metric(result: DetectionResult, truth: GroundTruth) -> float: ...
```

that scores one seizure's detections against its ground truth — **higher is
better**; return `float("nan")` to abstain on a seizure (it is skipped when
ranks are averaged).

The `truth` it receives has **core** fields that are always present
(`seizure_id`, `patient_id`, `recording_file`, `seizure_start`,
`seizure_onset_sec`, `channel_map`) and **annotation-derived** fields that exist
only when their metadata column — and the metric that needs it — is in use
(`thalamic_order` with the derived `thalamic_onset` / `is_md_involved`, and
`thalamic_onset_timing_s`). If your metric reads an annotation that wasn't
provided, abstain with `float("nan")` rather than scoring on its default.

Register it with the `@register` decorator:

```python
from ei_onset import register

@register("n_thalamic_detections")
def n_thalamic_detections(result, truth):
    contacts = {c for cs in truth.channel_map.values() for c in cs}
    return float(sum(1 for d in result.detections if d.channel in contacts))
```

`register` validates the metric the moment it is defined (it must be callable as
`metric(result, truth)` and return a real number), so a malformed metric fails
loudly at definition rather than deep inside a grid sweep.

Use it in tuning by name. From the Python API, include it in the metric list
passed to `grid_search` / `rank_aggregate`. From the CLI, put it in an importable
file and pass `--metrics-file`, then select it with `--metric`:

```bash
uv run ei-onset tune metadata.csv --channel-map channel_map.json \
    --metric thalamic_order_pairwise_agreement \
    --metric n_thalamic_detections \
    --metrics-file my_metrics.py
```

See [`examples/custom_metric.ipynb`](examples/custom_metric.ipynb) for a full
walkthrough and [`examples/custom_metric_plugin.py`](examples/custom_metric_plugin.py)
for a ready-to-use `--metrics-file`.

## Project structure

```bash
ei-onset/
├── README.md
├── LICENSE
├── pyproject.toml
├── Dockerfile
├── .dockerignore
├── .gitignore
├── .pre-commit-config.yaml
├── .github/
│   └── workflows/
│       └── tests.yml
├── src/
│   └── ei_onset/
│       ├── __init__.py
│       ├── bartolomei.py        # Energy ratio + Page-Hinkley CUSUM + EI (the published method)
│       ├── evaluation.py        # Ground truth + clinician-metric scorers
│       ├── tuning.py            # Grid search + rank aggregation
│       ├── io.py                # Cohort metadata / channel-map / seizure-onset loader
│       ├── montage.py           # Bipolar montage from BIDS electrodes.tsv
│       ├── visualization.py     # Traces, ER, propagation, CUSUM diagnostic
│       ├── report.py            # Self-contained HTML report
│       └── cli.py               # `ei-onset tune`
├── tests/
└── examples/
    ├── hyperparameter_tuning.py # tune via the Python API
    ├── custom_metric.ipynb      # write a user-defined metric
    ├── custom_metric_plugin.py  # importable metric for `tune --metrics-file`
    ├── tutorial.ipynb           # end-to-end walkthrough
    └── tutorial_data/           # synthetic fixture (recording, electrodes, metadata, map)
```

## Testing

```bash
pytest
```

Tests cover synthetic-data validation of the CUSUM detector, energy ratio computation against known signals, and rank aggregation correctness on toy inputs.

## Notebooks

The example notebooks under `examples/` are kept **output-free** in version
control via [`nbstripout`](https://github.com/kynan/nbstripout). The git filter
is declared in `.gitattributes`, but its definition lives in each clone's local
config — so **after cloning, run it once**:

```bash
uv run nbstripout --install
```

From then on, cell outputs are stripped automatically on every commit, even if
you run a notebook locally. (Notebook correctness is still checked: CI executes
them on every push.)

## Results

Quantitative results on a public iEEG dataset will be added here. (Suggested
sources: ieeg.org, OpenNeuro ds003844.)

## Why this exists

The current pipeline to compute channel involvement timing and EI are not onset-aware or order-aware, resulting in expert-tuned timings with final order of channel involvement that may differ from the expert observations of order. This is important for studies that are interested in analyzing the order of channel involvement. Our study focused on order of involvement of thalamic nuclei, and was interested in the role of MD thalamus in seizure propagation. Hence, we tuned the detector on multiple criteria simultaneously — *which* nucleus first, *what* nucleus order, *when* did the thalamic sites first get involved, *whether* MD was involved, and *in what order*. This repo treats those five signals as a multi-objective tuning target via rank aggregation, producing detectors that match clinical judgment.

## Citation

If you use this code, please cite:

```bibtex
@software{tan_ei-onset_2026,
  author = {...},
  title = {Seizure Onset Detection on Thalamic iEEG via CUSUM with Rank-Aggregated Tuning},
  year = {2026},
  url = {https://github.com/tshibei/ei-onset}
}
```

## References

Bartolomei, F., Chauvel, P., & Wendling, F. (2008). Epileptogenicity of brain structures in human temporal lobe epilepsy: a quantified study from intracerebral EEG. *Brain*, 131(7), 1818–1830.

Page, E. S. (1954). Continuous inspection schemes. *Biometrika*, 41(1/2), 100–115.

## License

MIT — see [LICENSE](LICENSE).

