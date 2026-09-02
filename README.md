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

GSProf follows four canonical execution stages:

1. **Projection** transforms active Gaussians into screen space and emits
   Gaussian--tile associations.
2. **Sorting** orders the associations and forms the ranges consumed by tiles.
3. **Blending** evaluates Gaussian contributions at pixels and performs alpha
   compositing.
4. **Backward** propagates and accumulates gradients when training or online
   optimization is enabled.

`Forward` denotes the complete Projection--Sorting--Blending path. Association
generation is an operation within Projection, while list or task organization
is an implementation mechanism rather than an additional stage.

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
