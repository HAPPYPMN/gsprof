# Evidence package for From Splats to Silicon

This snapshot accompanies the six-backend manuscript, including Faster-GS in
Figures 6(d), 8 and the backend supplement. It contains the original measured
records, literature operands, coverage ledger, instrumentation, and plotting
inputs for every empirical figure (4, 6, 7, 8, 9). Figures 1, 2, 3 and 5 are
conceptual diagrams, not measurements. No private survey checkout is needed
for the commands below.

## Tables 5–6 and Sections S3–S4

Run `gsprof analyze` from the checkout root after installing the package.
See the [extended measurements guide](extended/README.md) for the raw
records, result files, calculation rules and collection instructions.

## Rebuild from records (no GPU or dataset download)

From the repository root, using Python 3.9 or later (offline validation tested with Python 3.9.19):

```text
python -m pip install -r requirements-paper.txt
python scripts/rebuild_paper_records.py --output-dir build/records
python paper/scripts/aggregate_fig4.py --output build/fig4_aggregate.csv
python paper/scripts/verify_runtime_joins.py
python scripts/rebuild_paper.py --output-dir build/paper
python scripts/check_paper_bundle.py
```

The plotting command rebuilds all five figures from CSV inputs, including
reaggregation of the Figure 8 kernel records. It writes only to the specified
output directory. Select one figure with `--figure 4`, `6`, `7`, `8`, or `9`.
The record command validates the raw timing/count/kernel joins, reconstructs
complete reference stages per repetition, and exports 24 backend profiles,
106 matched conditions, and six method aggregates. Complete Forward timing
is independent of stage medians and NCU replay.

The runtime-join command also reconstructs 64 Local-GS matched conditions
and checks all 320 tile-view rows against the original count/timing records.
The preserved historical `pair_pipeline_ms_median` field in Figure 6 inputs
is a sum of four component medians; the complete Sorting median reconstructed
from per-repeat sums is separately exported in `validation/reference_profiles.csv`.

The exact manuscript appearance was generated on Windows with Calibri and
the pinned package versions. The scripts compare rendered PDF pixels and
page dimensions with the frozen expected figures; PDF timestamps need not
match. Calibri is an external font dependency and is not redistributed.
Install it under its own license for an exact visual rebuild. The CSV and
counter validations do not depend on fonts or the operating system.

## Navigation

| Material | Location |
|---|---|
| Per-figure inputs, collection entry points, commands and scopes | [FIGURES.json](FIGURES.json) |
| Backend repositories, commits and original run manifests | [BACKENDS.json](BACKENDS.json) |
| Source-level counter definitions and timing boundaries | [COUNTERS.md](COUNTERS.md) |
| GPU build and recollection instructions | [COLLECT.md](COLLECT.md) |
| Model acquisition and input hashes | [INPUTS.md](INPUTS.md) |
| Paper-by-metric matrix, selection rules and exact denominators | [COVERAGE.md](COVERAGE.md) |
| Literature source locations and numerical operands | [literature/](literature/) |
| Original repetitions, counters, manifests and kernel records | [raw/](raw/) |
| Immutable input and source checksums | [SHA256SUMS.json](SHA256SUMS.json) |

`SOURCE_FILES.csv` records where imported files came from in the original
workspace. Historical absolute paths in raw manifests are provenance, not
paths required by the offline commands. `reproduction/` retains earlier
preview names and frozen baseline assets because the approved rendering
scripts use them for regression checks. The current result is identified by
FIGURES.json and the repository-level commands above.

## Evidence boundaries

- Literature comparisons retain their original workload units, statistics,
  quality information and timing scopes. FlashGS's maximum association counts
  and average FPS, and HiGS's different tile units, are not silently converted
  into identical per-view work. CLM measures per-batch host-to-device bytes.
- Figure 6 Faster-GS is a two-scene testbed ablation; Figure 8 uses a different,
  matched native-call boundary on Truck. Neither is full Faster-GS training.
- The backend quality CSVs are quality scores against ground truth. Differences
  between scores are not direct distances between backend images.
- Source records are published as measured, including unavailable fields and
  earlier implementation-bin names. The canonical stage mapping is explicit.
- Recollecting measurements needs external models, datasets, CUDA and backend
  builds. Reproducing complete training and all results of cited methods is
  outside this package's claim.

Owned code is MIT-licensed. Reference-renderer derivatives, GLM and patches
retain their upstream licenses; see the repository THIRD_PARTY_NOTICES.md and
the adjacent license files. Primary paper PDFs and model/image datasets are
linked rather than redistributed.
