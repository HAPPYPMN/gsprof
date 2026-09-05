# GPU runtime profiling reproducibility

## Server and source roots

- Server: `124` (`officer`), GPU 0 fixed through `CUDA_VISIBLE_DEVICES=0`.
- R1 validated renderer: `/data/peiminnan/3dgs-survey-validation/pilot_e0_20260805`.
- New runtime experiment root: `/data/peiminnan/3dgs-runtime-profile-r1`.
- Local-GS official source commit: `cc141d1ab32c3aafe436b0ae312a4819d0e3601b`.
- Clean `git archive` SHA-256: `75bfce96240ed4a9182a60e693baa66d468d3a8812ddeab74d45d00410bfeae7`.
- Local-GS extension SHA-256: `e5c1fe1ff8c632cde7834e9b86923a04d96d89f69508a45b436c61de3f3eec02`.
- Same-source baseline extension SHA-256: `11910a7ba7112762883a719bdff3041bad87361f9790b77a70cfa5326cdcb214`.

The full package snapshot, compiler versions, and GPU/driver inventory are in
`provenance/environment_20260831.txt`.  Each formal run also contains a JSON
metadata record and a per-run `SHA256SUMS` file.

## R1: tile-list distribution

Upload `scripts/collect_tile_distribution.py`,
`scripts/run_tile_distribution_124.sh`, `scripts/run_tile_matrix_124.sh`, and
`config/tile_distribution_matrix.csv` to the matching paths under the remote
experiment root, then run:

```bash
/data/peiminnan/3dgs-runtime-profile-r1/scripts/run_tile_matrix_124.sh
```

The matrix consists of four trained 30K models, 16 official test views per
scene, approximately 800-pixel-wide images, and 8x8, 16x16, and 32x32 tiles.
It is count-only and joins the previously validated repeated timings by exact
scene/view/configuration keys.

Local validation and plotting:

```bash
python experiments/gpu_runtime_profiling/scripts/analyze_tile_distribution.py \
  --new-root experiments/gpu_runtime_profiling/results/tile_distribution \
  --historical-view-csv experiments/3dgs_workload_validation/results/pilot_e0_20260805/analysis/VIEW_LEVEL_COMBINED.csv \
  --out-dir experiments/gpu_runtime_profiling/analysis

python experiments/gpu_runtime_profiling/scripts/plot_tile_runtime.py \
  --paired-view-csv experiments/gpu_runtime_profiling/analysis/paired_view_metrics.csv \
  --out-dir experiments/gpu_runtime_profiling/figures
```

## R2: Local-GS same-source matched bracket

The optimized extension was built from the clean official archive in the
existing `gaussian_splatting` environment (Python 3.10, PyTorch 2.1.1+cu118,
CUDA 11.8).  The baseline uses the same source tree and toolchain; the audited
transform script switches exactly two call sites to the original
`preprocessCUDA` and `renderCUDA` functions retained in that source.

Formal timing matrix:

```bash
/data/peiminnan/3dgs-runtime-profile-r1/scripts/run_localgs_matrix_124.sh
```

The 12 planned runs are ordered as baseline-pre (four scenes), optimized
(four scenes), and baseline-post (four scenes).  Each run uses 16 fixed test
views, five warmups, and 30 repeats.  A terminal empty CSV record produced a
13th failed status only after all 12 planned runs had completed; the checked-in
matrix and runner now reject/skip empty records.  No completed run was rerun.

Association count matrix:

```bash
/data/peiminnan/3dgs-runtime-profile-r1/scripts/run_localgs_pair_matrix_124.sh
```

This invokes the same C++ forward paths once per view and records their
returned `num_rendered`, interpreted as the materialized Gaussian--tile pair
count.  Timed and count-pass image hashes are required to match.

Local validation and plotting:

```bash
python experiments/gpu_runtime_profiling/scripts/analyze_localgs_forward.py \
  --result-root experiments/gpu_runtime_profiling/results/localgs_forward \
  --pair-root experiments/gpu_runtime_profiling/results/localgs_pair_counts \
  --out-dir experiments/gpu_runtime_profiling/analysis/localgs

python experiments/gpu_runtime_profiling/scripts/plot_localgs_matched.py \
  --paired-view-csv experiments/gpu_runtime_profiling/analysis/localgs/localgs_paired_view_metrics.csv \
  --out-dir experiments/gpu_runtime_profiling/figures
```

## Known boundaries

- No cross-GPU FPS ranking is made.  Source-reported HiGS, Seele, and Local-GS
  profiler data remain separate from the RTX 3090 reproductions.
- Local-GS's official source leaves the forward radii write disabled in both
  tested paths.  `n_active` is therefore unavailable and is not interpreted.
- Nsight performance counters are not available to the current user on the
  server.  Branch, divergence, and L2-sector counters are consequently cited
  from the primary Local-GS paper rather than presented as reproduced data.
- The Local-GS timing comparison isolates the two retained source call sites,
  but those sites jointly cover optimized preprocessing and warp-coherent
  rendering.  The near-identical measured pair count rules out association
  reduction as the main explanation; it does not decompose the remaining
  speedup among hoisting, warp culling, and coherent blending.

