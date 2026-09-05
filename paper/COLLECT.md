# Collection and reconstruction commands

Run the CPU-only commands in [README.md](README.md) first. The historical
shell scripts and manifests preserve original paths; the commands below use
paths chosen by the reader. Recollection has not been rerun on a fresh GPU
environment for this packaging release. The published numbers are the
unchanged original measurements, not a new benchmark.

## Environment and inputs

The recorded GPU is RTX 3090, driver 550.54.14, CUDA 11.8, Python 3.10.
Reference and gsplat/FlashGS use PyTorch 2.6.0+cu118; Graphdeco, StopThePop,
Speedy-Splat and Faster-GS use 2.1.1+cu118 as recorded in BACKENDS.json.
Use separate environments for incompatible extensions. Install each pinned
upstream repository's dependencies and submodules; preserve its license.
NCU collection used the CUDA 12.1 Nsight Compute executable with the CUDA
11.8-built renderers. Model/camera acquisition is described in INPUTS.md.

In the Linux examples, `GSPROF` is the absolute path of this checkout;
`DATA_ROOT` and `MODEL_ROOT` contain the named scenes, and `LOADER` is
`$GSPROF/paper/collection/reference/loader` (bundled; no historical checkout). `WORK` is a new output
directory, never `paper/raw`.

## Reference counters, stage timers and tile study (Figures 6 and 7)

Copy the desired `paper/collection/reference/instrumented_tile{8,12,16,24,32}`
to a fresh source directory. Copy the contents of the bundled shared
`paper/collection/reference/third_party/` into that directory's `third_party/`.
For example, after setting the absolute environment variables above:

```bash
mkdir -p "$WORK"
export LOADER="$GSPROF/paper/collection/reference/loader"
cp -a "$GSPROF/paper/collection/reference/instrumented_tile16" "$WORK/tile16"
cp -a "$GSPROF/paper/collection/reference/third_party" "$WORK/tile16/third_party"
(cd "$WORK/tile16" && python setup.py build_ext --build-lib "$WORK/lib16" && python setup.py build_py --build-lib "$WORK/lib16")
python "$GSPROF/paper/collection/reference/profile_runner.py" \
  --code-root "$LOADER" --source-root "$WORK/tile16" \
  --data-root "$DATA_ROOT" --model-root "$MODEL_ROOT" --build-lib "$WORK/lib16" \
  --ssim-source "$LOADER/utils/loss_utils.py" \
  --scene truck --run-id tile_truck_30k_800_t16 --iteration 30000 \
  --width 800 --height 446 --tile-size 16 --start-view 0 --views 16 \
  --warmup 5 --repeats 30 --out-dir "$WORK/tile_truck_30k_800_t16"
```

For an exact SSIM implementation, use the bundled loss-utils file, whose bytes match
`ssim_source_sha256` from the original manifests. Forward
performance/counters do not depend on SSIM, but quality does. Repeat the
manifest `argv` parameters for the other conditions, replacing only paths.
20 reference runs cover the 7K/30K populations and tile8/16/32 conditions;
the extra tile12/24 raw records and scripts are under `raw/tile_extra` and
`collection/tile_extra`.

`collection/runtime/collect_tile_distribution.py` accepts the same explicit
code/data/model/build paths plus `--base-runner` pointing to the bundled
reference runner. It exports tile-list NPZ/CSV records. Original command
parameters are in each raw metadata JSON and `collection/runtime/config`.
Reconstruct the original tile8/16/32 derived records from the repository root:

```bash
python paper/collection/runtime/analyze_tile_distribution.py \
  --new-root paper/raw/runtime/tile_distribution \
  --historical-view-csv paper/data/VIEW_LEVEL_COMBINED.csv --out-dir build/tiles
```

## Local-GS matched conditions (Figure 6)

Use official Local-GS commit `cc141d1ab32c3aafe436b0ae312a4819d0e3601b`
listed in COLLECTIONS.json. In an isolated copy, run
`collection/runtime/make_localgs_same_source_baseline.py` on
`submodules/diff-gaussian-rasterization/cuda_rasterizer/forward.cu` to switch
exactly the two recorded call sites. Compile baseline and optimized builds
separately. Pair-count instrumentation is supplied under `collection/runtime/patches`;
count-enabled builds and timing builds are distinct.

The collection programs `benchmark_localgs_forward.py` and
`collect_localgs_pair_counts.py` take explicit `--code-root`, `--source-root`,
`--data-root`, `--model-root`, `--build-lib` and `--base-runner` arguments;
their `--help` lists the remaining required arguments. Repeat the exact
parameters in the bundled metadata and matrix CSVs. The baseline-pre,
optimized, baseline-post bracket is preserved. Rebuild their paired evidence:

```bash
python paper/collection/runtime/analyze_localgs_forward.py \
  --result-root paper/raw/runtime/localgs_forward \
  --pair-root paper/raw/runtime/localgs_pair_counts --out-dir build/localgs
```

## Six backends (Figure 8 and the memory/quality supplement)

Clone each repository and checkout its exact BACKENDS.json commit, then
initialize its pinned submodules. Graphdeco's extension commit is recorded
separately. Install the matching environment and extension using upstream
instructions. Backend probes are in `collection/backends/adapters`:
`graphdeco_probe.py`, `gsplat_r2.py`, `flashgs_probe.py`, `stopthepop_r2.py`,
`speedy_r2.py`. Run each from its corresponding repository directory so its
native imports resolve. Set `GRAPHDECO_REPO` for the Graphdeco adapter.
All take source/model/output arguments; FlashGS uses `--width 800 --height 446
--views 0 1 2 3`, while the others use `--resolution 800 --height 446
--views 0,1,2,3`. Set `--warmup 5 --repeats 30` for normal Forward timing.
Apply the archived FlashGS counter patch for the observed pair-producing IDs.
The exact launch assignment is the 532-row `data/canonical_kernel_mapping.csv`;
joint scopes are not split.

For Faster-GS, install `FasterGSTestbedCudaBackend` from the pinned
FasterGSTestbed branch. The portable copies change path resolution only;
original collection files are retained. The environment must also contain
the recorded Graphdeco legacy extension used by the loader/control call.

```bash
export GRAPHDECO_REPO=/path/to/pinned/graphdeco
export FASTERGS_REPO=/path/to/pinned/faster-gaussian-splatting
export GSPROF_SOURCE="$DATA_ROOT/truck" GSPROF_MODEL="$MODEL_ROOT/truck"
python "$GSPROF/paper/collection/portable/fastergs_fig8.py" --output "$WORK/faster-timing"
ncu --profile-from-start off --target-processes all --csv --page raw \
  --metrics gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,lts__t_bytes.sum \
  --log-file "$WORK/faster-ncu-view0.csv" \
  python "$GSPROF/paper/collection/portable/fastergs_fig8.py" \
  --views 0 --ncu --output "$WORK/faster-ncu-view0"
```

Repeat NCU capture independently for all four views. The five other adapters
use `FIG8_NCU_CAPTURE=1` with `--repeats 1` and the same NCU metrics. Never use
replay time as ordinary Forward latency. `collection/backends/evaluate_quality.py`
and the Faster-GS quality script retain the GT-based PSNR/SSIM/LPIPS calculation;
these are not pairwise output-distance measurements.

## Faster-GS source-matched ablation (Figure 6d)

With the same environment, run `collection/portable/fastergs_initial.py`
twice per scene with `--variant basis` and `--variant optimized_torch_adam`,
`--scene truck` or `bonsai`, `--width 800 --views 0,1,2,3 --warmup 5 --repeats 30`
and a fresh `--output` for each. Set GSPROF_SOURCE/MODEL to that scene first.
Only the `forward_independent` raw scope enters Figure 6d; Backward/Update
rows are retained but are not part of that point. This Python wrapper boundary
differs from the native Figure 8 call. Both disable Morton reordering and
separate SH buffers; these records do not represent every Faster-GS option.

## Literature and coverage (Figures 4 and 9)

No GPU collection applies. Fig4 uses `literature/fig4_sources` and the raw
73-row operand table. Run `python paper/scripts/aggregate_fig4.py --output
build/fig4_aggregate.csv` to reconstruct its 26 points. Fig9 uses the 62-row
paper-by-evidence matrix; `python paper/scripts/rebuild_evidence_coverage.py
--check` verifies all denominators. See COVERAGE.md for inclusion and coding.

## Public-loader integration check (v0.4.1)

The bundled collector and loader were smoke-tested on the recorded RTX3090
environment using Truck30K, view0,800x446,tile16,one warm-up and one repeat.
validation/loader_smoke/ retains this new check separately; no smoke timing
replaces a paper measurement. Resident/active/association/traversal/evaluation/
blend counts match the original view, and the count-enabled/normal output
difference is zero. This tests loader integration using the existing compiled
extension, not a fresh CUDA-environment build or all-scene recollection.
