# GSProf

GSProf is a small, evidence-aware interchange and synthesis tool for profiling
3D Gaussian Splatting systems. It turns backend-specific measurements into two
explicit CSV contracts:

- `profile`: per-view physical work, stage timing, end-to-end timing, traffic,
  memory, and quality;
- `matched`: a matched baseline/optimized pair with `W_base`, `W_opt`, `T_base`,
  and `T_opt`.

The core package uses only the Python standard library. Matplotlib is optional
and is used only for the compact matched-baseline figure.

## Why this boundary

3DGS repositories use incompatible CUDA extensions, PyTorch versions, timing
boundaries, and native counters. A reliable open-source contribution should not
pretend that one environment can install every backend. GSProf therefore
separates:

1. **capture adapters**, which run inside each repository's own environment;
2. **canonical records**, which preserve missing values and evidence level;
3. **validation and synthesis**, which run in one lightweight environment.

Paper-reported records and survey-reproduced records may appear in the same
synthesis only when their evidence labels and matched boundaries remain visible.
They are never silently pooled as one experiment.

## Standalone quick start

```powershell
python -m pip install -e ".[plot]"
python -m unittest discover -s tests -v
gsprof --help
```

The standalone repository contains the schema, validators, normalizers,
aggregator, plotting code, adapter contract, and tests. It deliberately does
not redistribute third-party repositories, datasets, trained checkpoints, or
the survey's full frozen evidence package.

## Rebuild with the survey artifact tree

When GSProf is checked out at `open_source/gsprof` inside the corresponding
survey artifact tree, run:

```powershell
$env:PYTHONPATH = "src"
python -m gsprof demo --repo-root ../.. --output-dir build/demo
```

The demo reads the frozen project artifacts and produces:

- `profiles.csv`: the 3090 workload characterization plus the five-backend
  same-input experiment;
- `matched_conditions.csv`: condition-level runtime synthesis;
- `matched_aggregate.csv`: geometric means, IQRs, full ranges, and
  `speedup/workload-reduction` residuals;
- `figures/runtime_matched.{pdf,svg,png}`;
- `catalog_report.json`: a path-level inventory check.

## Common commands

```powershell
gsprof normalize --kind workload-3090 --input INPUT.csv --output profiles.csv
gsprof normalize --kind same-input-backends --input INPUT.csv --output profiles.csv
gsprof normalize --kind localgs-matched --input INPUT.csv --output matched.csv
gsprof normalize --kind runtime-synthesis --input INPUT.csv --output matched.csv
gsprof validate --schema auto matched.csv
gsprof aggregate --input matched.csv --output aggregate.csv
gsprof plot-matched --input aggregate.csv --output-prefix figures/runtime
gsprof catalog --repo-root ../..
```

## Repository layout

```text
gsprof/
├── docs/                   schemas, architecture, and migration map
├── examples/               adapter and repository rebuild examples
├── src/gsprof/             dependency-light CLI, library, and data catalog
├── tests/                  deterministic unit tests
├── LICENSE_PENDING.md      release blocker, deliberately not a license
└── THIRD_PARTY_NOTICES.md  third-party boundary
```

## Current open-source readiness

The normalization, validation, aggregation, catalog, plotting, and adapter
bundle interfaces are runnable. Backend deployment still requires the original
repositories, their pinned commits, trained checkpoints, datasets, and CUDA
environments. Those large or third-party assets are not copied into this
directory. See [docs/MIGRATION_MAP.md](docs/MIGRATION_MAP.md) for the exact
mapping and [LICENSE_PENDING.md](LICENSE_PENDING.md) before public release.
