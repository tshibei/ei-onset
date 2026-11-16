<h1 align="center">Order-Aware Seizure Onset Detection & Epileptogenicity Index Computation for Intracranial EEG</h1>

<p align="center">
  <a href="https://github.com/tshibei/ei-onset/actions/workflows/tests.yml"><img src="https://github.com/tshibei/ei-onset/actions/workflows/tests.yml/badge.svg" alt="Tests"></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.10+-blue.svg" alt="Python 3.10+"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT"></a>
</p>

<p align="center">
  Automated seizure onset detection and Epileptogenicity Index (EI) computation on intracranial EEG, combining Page-Hinkley CUSUM change-point detection (Page et al., 1954) used in Bartolomei et al.'s paper (Bartolomei et al., 2008) with multi-objective hyperparameter tuning against clinician annotations.
</p>

This code was used for a manuscript under preparation. The url will be shared after the manuscript is published. 

---

## Quick Example on Synthetic iEEG Data

This project uses [`uv`](https://docs.astral.sh/uv/) for environment and dependency management. Install uv first ([instructions](https://docs.astral.sh/uv/getting-started/installation/)), then:

```bash
git clone https://github.com/tshibei/ei-onset.git
cd ei-onset
uv sync # creates a .venv/ and installs all locked dependencies
source .venv/bin/activate   # activate environment
```

Detect onsets and tune on synthetic iEEG data (derived from real patient data with per-channel Gaussian noise at a fraction of each channel's std).  Run from command line:

```bash
ei-onset tune examples/tutorial_data --plot
```

![Summary plot of patient TUT01, seizure 1](assets/summary_TUT01_1.png)

See [`examples/tutorial.ipynb`](examples/tutorial.ipynb) for an end-to-end
walkthrough.

---

## Why This Exists?

The current pipeline to compute channel involvement timing and EI are not onset-aware or order-aware, resulting in expert-tuned timings with final order of channel involvement that may differ from the expert observations of order. 

This is important for studies that are interested in analyzing the order of channel involvement. 

Our study focused on order of involvement of thalamic nuclei, and was interested in the role of MD thalamus in seizure propagation. Hence, we tuned the detector on multiple criteria simultaneously — *which* nucleus first, *what* nucleus order, *when* did the thalamic sites first get involved, *whether* MD was involved, and *in what order*. This repo treats those five signals as a multi-objective tuning target via rank aggregation, producing detectors that match clinical judgment.

---

## How it Works

This work implements the Bartolomei et al. (2008) epileptogenicity index pipeline, with a multi-objective hyperparameter tuning procedure for adapting the method to new datasets:

**Bartolomei et al. (2008) method (reimplemented):**
1. **Energy ratio feature** — sliding-window high-band/low-band power ratio (12.4–97 Hz / 3.5–12.4 Hz)
2. **Page-Hinkley CUSUM detector** — change-point detection on the energy ratio
3. **Epileptogenicity Index (EI)** — per-channel scoring by recruitment timing and high-frequency energy

**This work's contribution:**   
4. **Multi-objective hyperparameter tuning** — mean-rank aggregation (Borda-equivalent) across five clinician-derived evaluation metrics (recruitment order, onset channel correctness, thalamic involvement, onset timing within $\pm$ 5s, and MD order agreement)

---

## Quickstart

### Installation
This project uses [`uv`](https://docs.astral.sh/uv/) for environment and dependency management. Install uv first ([instructions](https://docs.astral.sh/uv/getting-started/installation/)), then:

```bash
git clone https://github.com/tshibei/ei-onset.git
cd ei-onset
uv sync # creates a .venv/ and installs all locked dependencies
source .venv/bin/activate   # activate environment
```

### Dataset
Your dataset should be in the [BIDS iEEG format](https://bids-specification.readthedocs.io/en/stable/modality-specific-files/intracranial-electroencephalography.html) — a directory of `sub-<id>/` folders. These are the necessary files:

```
dataset/
├── dataset_description.json
└── sub-<id>/
    └── ieeg/
        ├── sub-<id>_electrodes.tsv              # contact name, hemisphere, region
        ├── sub-<id>_recording-NN_ieeg.edf       # the recording (if stored locally)
        └── sub-<id>_recording-NN_events.tsv     # one row per seizure (below)
```

`ei-onset tune` discovers seizures by scanning for `sub-*/ieeg/*_events.tsv`;
`patient_id` comes from the `sub-<id>` folder and the recording from the matching
`ieeg` `.edf`. The per-region channel map is derived from the montage — each
bipolar channel's region token is its hemisphere plus the `electrodes.tsv`
region, e.g. `L_thal_ant`, taken from the channel's first contact in a
thalamic region (see [Montage](#montage); channels with an unknown region or no
hemisphere are dropped).

**`events.tsv`** — one row per seizure:

| column | meaning |
|---|---|
| `seizure_onset_s` | seizure onset in seconds from the recording start |
| `seizure_id` | seizure identifier |
| `thalamic_order` | recruitment order; `;` between ranks, `/` within a tie (e.g. `L_thal_post;L_thal_ant;L_thal_mid`). The thalamic onset is the first rank. |
| `thalamic_onset_timing_s` | annotated thalamic-onset latency (s) for the timing metric |

**`electrodes.tsv`** - one row per electrode:
| column | meaning |
|---|---|
| `name` | electrode name |
| `x`, `y`, `z` | 3D coordinates (optional) |
| `size` | size (optional) |
| `group` | shaft name (optional) |
| `hemisphere` | side of electrode, e.g. 'L' or 'R' (or 'n/a') |
| `type` | electrode type (e.g. depth; optional) |
| `region` | anatomical region (e.g. thal_ant, thal_mid, thal_post; any region containing 'unknown' will be skipped). a region prefix of 'thal' is used for tuning on metrics involving the thalamus. |

### Run the detector
Run from the command line 

```bash
ei-onset tune path/to/dataset
```

By default every subject in the dataset is tuned; restrict to specific ones with
`--subject` (comma-separated or repeated, with or without the `sub-` prefix),
e.g. `--subject sub-01,sub-02` or `--subject sub-01`.

This writes into a `results/` folder in the dataset (override with
`-o`/`--output-dir`): 
- `tuning.csv` (full grid, see **Detection Methodology** section below)
- `best_params.csv` (best params
per seizure)
- `onsets.csv` (per-channel detection + EI at the best params)
- `order.csv` (per-seizure region order by earliest onset, with the first region's
onset latency)

### Customizations

**Custom Grid/Parameter Sweep**   
To specify the grid, add `--grid key=v1,v2,v3,...` where the keys are `threshold` or `bias`. Repeat the phrase for each key. The default grid is stated in the **Detection Methodology** section below.

**Custom Metrics**   
Metrics are defined with `--metric <metric_name>` per metric. To use custom metrics, see instructions in the **Custom Metrics** section below. The default metrics (without using the `--metric` argument) are stated in the **Detection Methodology** section below. 

### Visualizations
**Result Figures**   
To visualize the results, add `--plot`. This writes `results/figures/summary_<patient>_<seizure>.png` per seizure — three stacked panels sharing one time axis (40 s either side of the seizure onset, clamped to the recording): raw traces, per-channel energy ratio, and a per-channel ER heatmap (each channel normalized to 0–1). A right-side bar chart shows the per-channel Epileptogenicity Index (`normalized_ei`, 0–1, with the raw EI annotated; non-recruited channels show `n/a`).

**Grid Diagnostics**     
To visualize how the individual threshold and bias values affect the detection and/or select a final grid (instead of the default), add `--grid-diagnostic`. The figure will be written into `results/figures/grid_diagnostic_<patient>_<seizure>.png`.

See [`examples/tutorial.ipynb`](examples/tutorial.ipynb) for an end-to-end
walkthrough.

## Detection Methodology

### Montage
An overlapping bipolar montage: adjacent contacts on each electrode shaft are paired (1-2, 2-3, 3-4, ...), including pairs that cross the midline; a solo contact with no neighbour is dropped, and contacts are never paired across a gap in numbering. Pairs are formed on every contact in `electrodes.tsv` before the region filter (`thal` by default), and a pair is kept when at least one of its contacts is in a matching region.

Each bipolar channel is labelled by the **one-contact rule**: it takes the region and hemisphere of its first contact that is in a matching region, e.g. `L_thal_ant`. That is the anode (first contact) when it is labelled, otherwise the cathode. So `RAT1-RAT2` with RAT2 outside the thalamus is labelled from RAT1, and a pair whose contacts are in different regions or hemispheres takes the anode's label.

### Ties in the recruitment order

Region onsets are grouped into ranks from the earliest onset of each group. Two onsets share a rank only when they are **less than 250 ms apart**, so on the 0.25 s detection grid a tie means the same detector step. This strict rule (`tie_rule="strict"`, the default) is used by the order, onset and MD-order metrics and by `order.csv`; `tie_rule="legacy"` keeps the previous rule, where a gap of exactly 250 ms tied or not depending on floating-point rounding.

### Feature: energy ratio

Sliding-window ratio of high-band (12.4–97 Hz) to low-band (3.5–12.4 Hz) power, computed from a single periodogram per 1.0 s window (0.25 s step). The ratio rises sharply at seizure onset due to the well-documented shift toward high-frequency activity.

### Detector: Page-Hinkley CUSUM

The cumulative statistic is

$$U_N = \sum_{n=1}^{N} \left(ER[n] - \overline{ER}_{n} - \nu\right), \quad \overline{ER}_{n} = \frac{1}{n}\sum_{k=1}^{n} ER[k]$$

The null hypothesis is rejected when $(U_N - u_N) > \lambda$, where $u_N = \min(U_n,\; n=1 \ldots N)$, and the onset is the argmin of $U$ before the alarm. The detector fires at most once per channel.

The change-point search runs over an **onset-aligned detection window**: energy-ratio windows that begin at the annotated seizure onset and span the following 3 minutes, so detections are post-onset by construction. A change point landing in the window *at* the onset is not counted (a channel already active at onset is not a recruitment).

### Epileptogenicity Index

Per Bartolomei et al. (2008):

$$EI_i = \frac{1}{N_{di} - N_0 + \tau} \cdot \sum_{n=N_{di}}^{N_{di} + H} ER_i[n]$$

where $N_{di}$ is the detection time on channel $i$, $N_0$ is the annotated seizure onset (`seizure_onset_s` in the recording's `events.tsv`), $\tau$ guards against division by zero, and $H$ is the energy summation window in seconds. A channel detected before the seizure onset is not engaged (EI is NaN). Channels recruited earlier with stronger high-frequency energy score higher. Following the values in the cited paper, $\tau$ is defined as 1, and $H$ is defined as five seconds. 

### Hyperparameter Tuning via Rank Aggregation

The detector's swept parameters are the drift `bias` (ν) and `threshold` (λ). Rather than optimizing a single scalar metric, we evaluate each candidate configuration against five clinician-derived metrics per seizure. 

**Metrics**

1. **Thalamic nuclei recruitment order** (`thalamic_order_pairwise_agreement`) — pairwise agreement between annotated and detector-determined channel recruitment order
2. **Onset correctness** (`thalamic_onset_jaccard`)— does the predicted earliest channel(s) match the annotated first channel(s)?
3. **MD thalamus involvement** (`md_involvement_accuracy`) — does the involvement set match the annotated yes/no for MD thalamus recruitment?
4. **Onset timing** (`thalamic_onset_timing_within5s`) — is the predicted thalamic site onset within 5 seconds of the annotated onset?
5. **MD thalamus recruitment order** (`md_order_agreement`) — pairwise order + involvement agreement for the two MD (medial-dorsal, `L_thal_mid`/`R_thal_mid`) sides (which side first, or simultaneous), with partial credit for near-misses

Candidates are ranked within each metric per seizure (ties share the average rank), then ranks are averaged across metrics, skipping any metric that is NaN for a candidate. The configuration with the lowest mean rank wins per seizure. This linear mean-rank aggregation is equivalent to a Borda count when every metric scores every candidate without ties. Aggregation is per-seizure; there is no cross-seizure roll-up.

**Parameter sweep**   
The parameter sweep includes:  
- ν ∈ [0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
- λ ∈ [0.03, 0.1, 0.3, 1.0, 3.0, 10.0]

## Custom Metrics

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
ei-onset tune path/to/dataset \
    --metric thalamic_order_pairwise_agreement \
    --metric n_thalamic_detections \
    --metrics-file my_metrics.py
```

> **Note:** passing `--metric` *replaces* the default five-metric set — it does
> not add to it. To tune on your custom metric **alongside** the built-ins, list
> every metric you want explicitly (all five defaults plus your own); any default
> you omit is dropped from the objective. Each run echoes the resolved set
> (`Tuning on N metric(s): …`) so you can confirm what is actually being
> optimized. The example above tunes on just two metrics by design.

See the **"Writing a custom metric"** section of
[`examples/tutorial.ipynb`](examples/tutorial.ipynb) for a full walkthrough, and
[`examples/tutorial_data/custom_metric_plugin.py`](examples/tutorial_data/custom_metric_plugin.py)
for a ready-to-use `--metrics-file`.

---

## Project Structure

```bash
ei-onset/
├── README.md
├── LICENSE
├── pyproject.toml
├── uv.lock
├── Dockerfile
├── .dockerignore
├── .gitignore
├── .pre-commit-config.yaml
├── .github/
│   └── workflows/
│       └── tests.yml
├── assets/
│   └── summary_TUT01_1.png      # figure embedded in this README
├── src/
│   └── ei_onset/
│       ├── __init__.py
│       ├── bartolomei.py        # Energy ratio + Page-Hinkley CUSUM + EI (the published method)
│       ├── evaluation.py        # Ground truth + clinician-metric scorers
│       ├── tuning.py            # Grid search + rank aggregation
│       ├── io.py                # BIDS dataset discovery (events.tsv) + recording loader
│       ├── montage.py           # Bipolar montage + region channel map from BIDS electrodes.tsv
│       ├── visualization.py     # Summary (traces + ER + heatmap), CUSUM diagnostic
│       └── cli.py               # `ei-onset tune`
├── tests/                       # pytest suite
└── examples/
    ├── tutorial.ipynb           # end-to-end walkthrough (incl. custom metrics)
    └── tutorial_data/           # synthetic BIDS fixture (recording, electrodes, events)
        ├── make_synthetic.py    # regenerates the fixture
        └── custom_metric_plugin.py  # importable metric for `tune --metrics-file`
```

---

## License

MIT — see [LICENSE](LICENSE).

## Citation

If you use this code, please cite:

```bibtex
@software{tan_ei-onset_2026,
  author  = {Tan, Ashley Shibei},
  title   = {ei-onset: multi-objective tuning for order-aware EI framework on iEEG},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/tshibei/ei-onset},
  note    = {Manuscript in preparation}
}
```

## References

Bartolomei, F., Chauvel, P., & Wendling, F. (2008). Epileptogenicity of brain structures in human temporal lobe epilepsy: a quantified study from intracerebral EEG. *Brain*, 131(7), 1818–1830.

Page, E. S. (1954). Continuous inspection schemes. *Biometrika*, 41(1/2), 100–115.



