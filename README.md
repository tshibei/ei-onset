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

Input is a **BIDS iEEG dataset** — a directory of `sub-<id>/` folders:

```
dataset/
├── dataset_description.json
└── sub-<id>/
    ├── sub-<id>_scans.tsv                       # external recordings only (see below)
    └── ieeg/
        ├── sub-<id>_electrodes.tsv              # contact name, hemisphere, region
        ├── sub-<id>_recording-NN_ieeg.edf       # the recording (if stored locally)
        └── sub-<id>_recording-NN_events.tsv     # one row per seizure (below)
```

`ei-onset tune` discovers seizures by scanning for `sub-*/ieeg/*_events.tsv`;
`patient_id` comes from the `sub-<id>` folder and the recording from the matching
`ieeg` `.edf`. The per-region channel map is derived from the montage — each
bipolar channel's region token is its hemisphere plus the `electrodes.tsv`
region, e.g. `L_thal_ant` (contacts with an unknown region or no hemisphere are
dropped).

**`events.tsv`** — one row per seizure:

| column | meaning |
|---|---|
| `seizure_onset_s` | seizure onset in seconds from the recording start |
| `seizure_id` | seizure identifier |
| `thalamic_order` | recruitment order; `;` between ranks, `/` within a tie (e.g. `L_thal_post;L_thal_ant;L_thal_mid`). The thalamic onset is the first rank. |
| `thalamic_onset_timing_s` | annotated thalamic-onset latency (s) for the timing metric |

**External recordings** — when the `.edf` isn't stored in the dataset, each
patient's `sub-<id>_scans.tsv` maps the recording `filename` to a relative
`source_path`, resolved at load time as `$RECORDINGS_ROOT / source_path`:

```bash
export RECORDINGS_ROOT="/path/to/recordings"
```

Run it from the command line (prefix `uv run`, or activate `.venv` first — see Installation):

```bash
uv run ei-onset tune path/to/dataset \
    --grid threshold=0.03,0.1,0.3,1.0 --grid bias=0.01 \
    --metric thalamic_order_pairwise_agreement \
    --metric thalamic_onset_jaccard \
    --metric thalamic_onset_timing_within5s \
    --metric md_involvement_accuracy \
    --metric md_order_agreement \
    --plot --grid-diagnostic
```

By default every subject in the dataset is tuned; restrict to specific ones with
`--subject` (comma-separated or repeated, with or without the `sub-` prefix),
e.g. `--subject sub-01,sub-02` or `--subject sub-01`.

This writes into a `results/` folder in the dataset (override with
`-o`/`--output-dir`): `tuning.csv` (full grid), `best_params.csv` (best params
per seizure), `onsets.csv` (per-channel detection + EI at the best params), and
`order.csv` (per-seizure region order by earliest onset, with the first region's
onset latency), plus optional `onsets_<patient>_<seizure>.png` and
`cusum_<patient>_<seizure>.png`.

See [`examples/tutorial.ipynb`](examples/tutorial.ipynb) for an end-to-end
walkthrough and [`examples/`](examples/) for runnable scripts.

## Method

### Montage
An overlapping bipolar montage: adjacent contacts on each electrode shaft are paired (1-2, 2-3, 3-4, ...), including pairs that cross the midline; a solo contact with no neighbour is dropped. Each bipolar channel is labelled by its anode (first contact) region and hemisphere, e.g. `L_thal_ant`.

### Feature: energy ratio

Sliding-window ratio of high-band (12.4–97 Hz) to low-band (3.5–12.4 Hz) power, computed from a single periodogram per 0.5 s window (0.25 s step). The ratio rises sharply at seizure onset due to the well-documented shift toward high-frequency activity.

### Detector: Page-Hinkley CUSUM

The cumulative statistic is

$$U_N = \sum_{n=1}^{N} \left(ER[n] - \overline{ER}_{n} - \nu\right), \quad \overline{ER}_{n} = \frac{1}{n}\sum_{k=1}^{n} ER[k]$$

The null hypothesis is rejected when $(U_N - u_N) > \lambda$, where $u_N = \min(U_n,\; n=1 \ldots N)$, and the onset is the argmin of $U$ before the alarm. The CUSUM is searched **from the annotated seizure onset onward**, so detections are post-onset by construction; the detector fires once per channel.

### Epileptogenicity Index

Per Bartolomei et al. (2008):

$$EI_i = \frac{1}{N_{di} - N_0 + \tau} \cdot \sum_{n=N_{di}}^{N_{di} + H} ER_i[n]$$

where $N_{di}$ is the detection time on channel $i$, $N_0$ is the annotated seizure onset (`seizure_onset_s` in the recording's `events.tsv`), $\tau$ guards against division by zero, and $H$ is the energy summation window in seconds. A channel detected before the seizure onset is not engaged (EI is NaN). Channels recruited earlier with stronger high-frequency energy score higher. Following the values in the cited paper, $\tau$ is defined as 1, and $H$ is defined as five seconds. 

### Hyperparameter tuning via rank aggregation

The detector's swept parameters are the drift `bias` (ν) and `threshold` (λ). Rather than optimizing a single scalar metric, we evaluate each candidate configuration against five clinician-derived metrics per seizure:

1. **Recruitment order** — pairwise agreement between annotated and detector-determined channel recruitment order
2. **Onset correctness** — does the predicted earliest channel(s) match the annotated first channel(s)?
3. **MD involvement** — does the involvement set match the annotated yes/no for MD thalamus recruitment?
4. **Onset timing** — is the predicted thalamic site onset within 5 seconds of the annotated onset?
5. **MD order** — pairwise order + involvement agreement for the two MD (medial-dorsal, `L_thal_mid`/`R_thal_mid`) sides (which side first, or simultaneous), with partial credit for near-misses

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
(`seizure_id`, `patient_id`, `recording_file`, `seizure_onset_sec`,
`channel_map`) and **annotation-derived** fields that exist only when their
`events.tsv` column — and the metric that needs it — is in use (`thalamic_order`
with the derived `thalamic_onset` / `is_md_involved`, and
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
uv run ei-onset tune path/to/dataset \
    --metric thalamic_order_pairwise_agreement \
    --metric n_thalamic_detections \
    --metrics-file my_metrics.py
```

See the **"Writing a custom metric"** section of
[`examples/tutorial.ipynb`](examples/tutorial.ipynb) for a full walkthrough, and
[`examples/tutorial_data/custom_metric_plugin.py`](examples/tutorial_data/custom_metric_plugin.py)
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
│       ├── io.py                # BIDS dataset discovery (events.tsv) + recording loader
│       ├── montage.py           # Bipolar montage + region channel map from BIDS electrodes.tsv
│       ├── visualization.py     # Traces, ER, propagation, CUSUM diagnostic
│       ├── report.py            # Self-contained HTML report
│       └── cli.py               # `ei-onset tune`
├── tests/
└── examples/
    ├── tutorial.ipynb           # end-to-end walkthrough (incl. custom metrics)
    └── tutorial_data/           # synthetic BIDS fixture (recording, electrodes, events)
        ├── make_synthetic.py    # regenerates the fixture
        └── custom_metric_plugin.py  # importable metric for `tune --metrics-file`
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

