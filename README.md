# GSProf

GSProf is a lightweight interchange and analysis toolkit for profiling 3D
Gaussian Splatting systems. It converts backend-specific measurements into two
portable CSV contracts:

- `profile`: per-view physical work, canonical stage timing, end-to-end timing,
  data traffic, memory use, and quality;
- `matched`: paired baseline and optimized records with their workload and
  execution-time measurements.

The package uses only the Python standard library.

## Reproduce the TVCG paper

From a clean checkout, use Python 3.9 or newer. The table analysis uses only the standard library and runs on CPU.

```bash
git clone --branch paper --single-branch https://github.com/HAPPYPMN/gsprof.git
cd gsprof
python -m pip install -e .
gsprof paper
```

Results appear under `build/matched/`. Start with `sh3_layouts.csv` for main Table 5, `sh_ranges.csv` for timing and physical DRAM, and `five_mode_routes.csv` for 120 Hz budgets. The [paper guide](paper/matched/README.md) maps the remaining outputs to the supplement and includes a GPU collection example. The [original layout-suite guide](paper/extended/README.md) documents the earlier `gsprof analyze` interface.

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

## Original figure evidence (introduced in v0.4.1)

The [paper bundle](paper/README.md) contains the inputs and collection source
for the current *From Splats to Silicon* manuscript. It is self-contained for
offline validation and figure reconstruction; no private survey tree is needed.

```bash
python scripts/check_paper_bundle.py
python scripts/rebuild_paper_records.py
python -m pip install -r requirements-paper.txt
python paper/scripts/aggregate_fig4.py --output build/fig4_aggregate.csv
python scripts/rebuild_paper.py --output-dir build/paper
```

Published exports contain **24 views from six backends**, including Faster-GS;
**320 reference views / 9,600 repetitions**; **532 NCU launches**; and
**106 matched conditions / six method aggregates**. Original records remain
under `paper/raw`; normal Forward timing and profiler replay are separate.
`N_active` is observed after projection and footprint acceptance in these
collectors, not the number submitted to Projection; see [counter sites](paper/COUNTERS.md).

Use [FIGURES.json](paper/FIGURES.json) for each empirical figure's input records,
provenance, collector and generation command. [COVERAGE.md](paper/COVERAGE.md)
links the 62-paper audit matrix, evidence locators, applicability rules and all
numerators/denominators. [COLLECT.md](paper/COLLECT.md) explains GPU recollection,
upstream dependencies and model acquisition. Exact approved figure appearance
uses the pinned plotting packages and Calibri font (not redistributed).

The old `gsprof demo --repo-root ...` and `validate_real_records.py` interfaces
remain legacy external-tree adapters. Their historical five-backend input
layout is not the current release reproduction command. Package version 0.5.1
continues to use schema 3.0; see [field definitions](docs/ARCHITECTURE.md).

Standalone diagnostic plots can be regenerated after the record rebuild:
`python scripts/plot_stage_validation.py`. They are repository diagnostics,
separate from the unchanged manuscript figures.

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

## Citation

If you find this project useful in your research, please cite:

```bibtex
@article{pei2026splats,
  title   = {From Splats to Silicon: A Workload-Centric Survey of Efficient 3D Gaussian Splatting},
  author  = {Pei, Minnan and Dong, Qiwei and Zhou, Yihan and Li, Gang and Zhu, Yuchen and Zhao, Wenju and Long, Zhongtian and Wang, Siting and Zhu, Zeyu and Wang, Peisong and Cheng, Jian},
  journal = {arXiv preprint arXiv:2609.06157},
  year    = {2026}
}
