# GSProf

GSProf is a lightweight interchange and analysis toolkit for profiling 3D
Gaussian Splatting systems. It converts backend-specific measurements into two
portable CSV contracts:

- `profile`: per-view physical work, canonical stage timing, end-to-end timing,
  data traffic, memory use, and quality;
- `matched`: paired baseline and optimized records with their workload and
  execution-time measurements.

The package uses only the Python standard library.

## Workload and stage model

GSProf retains three forward stages:

1. **Projection** performs visibility checks, projection, attribute computation,
   and footprint computation.
2. **Sorting** performs association prefix scans, record/key generation,
   ordering, and tile-range construction.
3. **Blending** traverses candidates, computes response/alpha, checks
   contributions, accumulates color, and applies early termination.

`Backward` contains gradient computation and reduction. Optimizer steps,
densification, and pruning belong to `Update`. `Forward` is independently timed
around the complete rendering call. It is never the sum of stage medians.

For the reference renderer, `pair_scan` and `pair_materialize` belong to Sorting.
Each repetition is summed by stage **before** computing the median or p95.
Without repetitions, the Sorting median stays unavailable; a separately named
sum of component medians is retained. A sorting-kernel timer is not a complete
Sorting-stage timer. Fused kernels retain their joint scope without allocation.
NCU replay buckets use separate `ncu_*` fields, including joint and unassigned
work; they never replace normal-run stage or Forward timings.

The workload counters connect scene state to these stages:
`N_resident`, `N_active`, `N_pair`, `N_candidate`, `N_eval`, and `N_blend`.
Unavailable measurements remain empty instead of being encoded as zero.

## Installation and tests

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
gsprof --help
```

The command-line interface provides schema validation, normalization,
matched-condition aggregation, and catalog checks:

```bash
gsprof normalize --kind workload-3090 --input INPUT.csv --output profiles.csv
gsprof normalize --kind same-input-backends --input INPUT.csv --output profiles.csv
gsprof normalize --kind localgs-matched --input INPUT.csv --output matched.csv
gsprof normalize --kind runtime-synthesis --input INPUT.csv --output matched.csv
gsprof validate --schema auto matched.csv
gsprof aggregate --input matched.csv --output aggregate.csv
gsprof catalog --repo-root PATH_TO_SURVEY_ARTIFACTS
```

## Rebuild the survey records

When GSProf is located at `open_source/gsprof` inside the accompanying survey
artifact tree, run:

```powershell
$env:PYTHONPATH = "src"
python -m gsprof demo --repo-root ../.. --output-dir build/demo
```

The command produces:

- `profiles.csv`: 320 controlled workload records and 20 same-input backend
  records;
- `matched_conditions.csv`: 98 matched runtime conditions;
- `matched_aggregate.csv`: five condition-level summaries;
- `catalog_report.json`: availability of the registered inputs and entry points.

Each record carries its source type and locator. Matched records also preserve
the baseline, optimized configuration, input condition, and timing scope.

`workload-3090` discovers `../profiles/RUN_ID/timing_raw.csv` relative to the
input directory, or accepts `--timings-root`. `same-input-backends` discovers
the adjacent `ncu_kernel_raw_normalized.csv`, or accepts `--kernels`.
Explicit paths are required to exist. Existing measurements are read-only.

## v0.3.0 validation and plots

Schema 3.0 separates complete stage timing, sorting-kernel timing, and replay
kernel buckets. See [field definitions and migration](docs/ARCHITECTURE.md).
Rebuild the release statistics and standalone plots from existing records:

```bash
python scripts/validate_real_records.py --repo-root ../..
python -m pip install -e ".[plots]"
python scripts/plot_stage_validation.py
```

The validation checks repeat identities, exact operation partitioning, original
Forward medians, NCU launch identities, and timing conservation. Results are
stored under `validation/`; figures under `figures/`. These are repository
artifacts; the accompanying manuscript's data and figures are not overwritten.

![Reference stage timing](figures/reference_stage_timing.svg)

![Separate NCU replay scopes](figures/backend_replay_scopes.svg)

## Repository layout

```text
gsprof/
├── docs/                   stage model, schemas, and adapter contract
├── examples/               adapter and artifact-rebuild examples
├── src/gsprof/             CLI, schemas, normalizers, and aggregation
├── tests/                  deterministic unit tests
├── LICENSE                 software license
└── THIRD_PARTY_NOTICES.md  upstream software and data boundary
```

GSProf is available at <https://github.com/HAPPYPMN/gsprof>.

## License

GSProf is released under the [MIT License](LICENSE). Third-party software and
data retain their original licenses and distribution terms.
