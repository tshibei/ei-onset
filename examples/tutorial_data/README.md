# ei-onset tutorial dataset (synthetic, BIDS)

A tiny, non-patient iEEG dataset in [BIDS](https://bids.neuroimaging.io/) layout
used by `examples/tutorial.ipynb` and the CLI tutorial. A single synthetic
seizure with thalamic-style depth contacts and staggered rapid-discharge bursts
— no real patient data. Regenerate with:

```bash
uv run python examples/tutorial_data/make_synthetic.py
```

## Layout

```
tutorial_data/
├── dataset_description.json
├── README.md
├── make_synthetic.py                          # regenerates the recording/electrodes/events
├── custom_metric_plugin.py                     # example metric for `tune --metrics-file`
└── sub-TUT01/
    └── ieeg/
        ├── sub-TUT01_electrodes.tsv            # contact name, hemisphere, region
        ├── sub-TUT01_recording-01_ieeg.edf     # the recording
        └── sub-TUT01_recording-01_events.tsv   # one row per seizure (below)
```

## `custom_metric_plugin.py`

A ready-to-use example of a **user-defined metric** (`n_thalamic_detections`)
in the form `ei-onset tune --metrics-file` loads — a plain module that registers
one or more metrics with `@register` at import time. The tutorial notebook's
"Writing a custom metric" section walks through writing one; this file is what
the CLI example points at:

```bash
uv run ei-onset tune examples/tutorial_data \
    --grid threshold=0.03,0.1,0.3,1.0 --grid bias=0.01 \
    --metric thalamic_order_pairwise_agreement \
    --metric n_thalamic_detections \
    --metrics-file examples/tutorial_data/custom_metric_plugin.py
```

## `events.tsv`

One row per seizure. Columns:

| column | meaning |
|---|---|
| `seizure_onset_s` | seizure onset in seconds from the recording start |
| `seizure_id` | seizure identifier |
| `thalamic_order` | annotated recruitment order; `;` between ranks, `/` within a tie. Region tokens are `{L,R}_{region}` from `electrodes.tsv` (e.g. `L_thal_ant`). |
| `thalamic_onset_timing_s` | annotated thalamic-onset latency (s) for the timing metric |

`ei-onset tune` discovers seizures by scanning this dataset for
`sub-*/ieeg/*_events.tsv`; `patient_id` comes from the `sub-<id>` folder and the
recording from the matching `ieeg` `.edf`.
