# Reproducing the approved Fig. 6 and Fig. 8

Run from the paper repository root:

```text
python scripts/plot_runtime_workload_execution.py
python scripts/plot_same_input_backends.py
```

These entry points regenerate the approved figures from the frozen inputs in
this directory and copy PDF/PNG/SVG outputs into the root figures directory.
They do not download data or run GPU experiments. Fig. 6 keeps its three tile
panels and uses the approved asinh axes for panel (d). Fig. 8 keeps its four
panels, original canvas and original legend position.

## Evidence

The Faster-GS point and row use the official FasterGSTestbed commit
`7ebae160fa1bc388f082bd4ec74316de6dd9992a`, with seven rasterizer flags enabled,
without Morton ordering or split-SH. Fig. 6 compares its basis and optimized
paths within eight scene/view conditions. Fig. 8 uses the same frozen Truck
checkpoint and four views as the existing backends, with 5 warmups and 30
independent native-call timings per view. Counters were collected separately
on RTX 3090 GPU 0, server 124. The full raw experiment remains in the survey
workspace `experiments/fastergs_profile_20260905`; this bundle freezes the
verified plotting inputs and per-kernel measurement records.

## Stage mapping in Fig. 8

- Projection: visibility, projection, attributes and footprint. gsplat's
  packed-Gaussian compaction scan, camera inversion and SH/color operations
  belong here; they are not association prefix scans.
- Sorting: association scans, record/key generation, radix-sort kernels and
  tile-range construction. The complete group is not a single sorting kernel.
- Blending: candidate traversal, response/alpha, contribution checks,
  accumulation, early termination and forward intermediate-state storage.
- Projection+Sorting (hatched): FlashGS's fused projection/association-record
  kernel and Faster-GS's fused projection/depth-key-generation kernel. Their
  measured times are kept whole, without estimated splitting.
- Other kernels: framework initialization/copy work outside identified stage
  kernels; this is overhead, not an additional semantic rendering stage.

The measured StopThePop configuration has sort_mode=0 (GLOBAL), not local
sorting inside blending. Source evidence is frozen in `fig8/stage_r3/source`:
FlashGS commit `cdfc4e4002318423eda356eed02df8e01fa32cb6`, gsplat commit
`937e29912570c372bed6747a5c9bf85fed877bae`, StopThePop commit
`859b11bde9195e19a1c40536e1ab16765b64b365`, and the FasterGS header above.

All 532 original kernel records are assigned exactly once. Sum kernel times
within each view and stage before taking four-view medians. For the stacked
display, normalize stage medians by their sum (medians are not additive).
Complete forward latency remains independently timed, and DRAM totals and
workload counts are unchanged. Canonical stage records are exported to
`data/canonical_kernel_mapping.csv`, `data/same_input_backend_per_view.csv`
and `data/same_input_backend_summary.csv` at the repository root. The older
implementation-bin fields remain archived under `fig8/stage_r3/inputs` and
must not be mistaken for the current canonical stage fields.

No optimizer, densification or pruning time is included in these forward
figures. Backward/training results from the broader experiment are not added.
