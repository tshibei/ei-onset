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
└── sub-TUT01/
    └── ieeg/
        ├── sub-TUT01_electrodes.tsv            # contact name, hemisphere, region
        ├── sub-TUT01_recording-01_ieeg.edf     # the recording
        └── sub-TUT01_recording-01_events.tsv   # one row per seizure (below)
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
