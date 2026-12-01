# Reproduce the paper measurements

From the root of the `paper` branch:

```bash
python -m pip install -e .
gsprof paper
```

Python 3.9+ and the standard library suffice. The command writes `build/matched/` and verifies the matched-record fingerprints in [the paper manifest](../SHA256SUMS.json). Use `gsprof paper --output DIRECTORY` to select another destination.

| Paper result | Output | Measurement and reduction |
|---|---|---|
| Main Table 5, original four Truck views in S3, anchor-zero replays in S4.1 | `sh3_layouts.csv`, `backend_quality.csv`, `kernel_replays.csv` | Retained single-route layout/memory suite, four-view fidelity checks, and 120 independent Nsight Systems replay rows. |
| S3 six backends | `six_backends.csv`, `backend_pairs.csv` | Median of per-photo Forward medians and ground-truth PSNR, SSIM and LPIPS on 127 views at width 800. The paired PSNR delta is computed before aggregating. DRAM ratios exist only for the 16 separately profiled Graphdeco–gsplat views. FlashGS reserves 32 Mi association entries in this suite. |
| S4.1 SH materialization | `sh_anchors.csv`, `sh_ranges.csv` | 4 scenes × 2 widths × 5 photo anchors. Share is 100 × (materialized − indexed)/(packed − indexed) in unprofiled Forward time. DRAM reductions compare bytes read plus written at the same anchor. The SH0/SH3 column compares the two packed-to-indexed time differences in ms. |
| S4.2 decoding | `compgs_full.csv` | 251 Truck cameras × 2 codebooks × 2 widths. For each view, take each schedule’s median across 20 calls, then subtract. The scene median of those differences and the ratio of the two scene medians are distinct columns. |
| S4.3 tiling | `tile_granularity.csv` | Normalize each view to its own tile-16 time before taking scene medians. Report all five tile widths and the photos with no intermediate tile faster than both endpoints. |
| S4.3 photo gates | `heldout_quality.csv` | Compare each mode with Packed on the same test photo. All three limits must hold: PSNR loss ≤ 0.2 dB, SSIM loss ≤ 0.005, LPIPS increase ≤ 0.01. Both widths use the same 127 photos. |
| S4.3 trajectories | `five_mode_routes.csv`, `route_order.csv` | 349,200 CUDA-event calls: five modes × 30 repeats × 97 poses × 12 routes × 2 widths. Reduce repeats per pose first. Count a miss strictly above 1000/120 ms. A reversal requires opposite nonzero signs at the two widths. |
| S4.3 near plane and diagnostic replay | `near_plane_conditions.csv`, `graphdeco_stage_replay.csv` | Count conditions with at least one pose improving or worsening by more than 10⁻⁵ RGB MAE against Graphdeco. Frame-60 stage times come from the separate diagnostic replay. |

The [input directory](records/) includes raw per-call route and codec timings, per-photo five-mode quality scores, paired SH measurements, per-photo backend measurements, per-view tile records and per-condition near-plane results. Compressed CSV files use ordinary gzip. [Route manifests](records/routes.json) identify the five photographed anchors of each path. The [original suite](../extended/README.md) supplies the retained layout, memory and replay inputs.

## Collect a matched case on GPU

Use the Linux CUDA environment and asset layout in the [collection guide](../extended/COLLECT.md). Set `GSPROF_ASSETS` to the model/data root and `CUDA_VISIBLE_DEVICES` to the GPU selected for the comparison. The following commands run the published collectors on a single original Truck route and anchor. Choose fresh output directories for timing runs.

```bash
C=paper/extended/collect
mkdir -p build/recollect
python "$C/matched_routes.py" truck 800 route 0,3,6,9,12 build/recollect/truck_route0
python "$C/anchor.py" --scene truck --width 800 --frame 0 --out build/recollect/truck_anchor0
python "$C/width_control.py" truck 800 build/recollect/truck_sh_width
```

For photo gates, use `photos` in place of `route` and pass the full comma-separated test indices (0–31 for Truck). Use the manifest for route indices at other widths and scenes. The five-anchor suite uses frames 0, 24, 48, 72 and 96. For CompGS, [full_codec.py](../extended/collect/full_codec.py) takes the released Truck codebook via `--model`, plus `--views 251 --width 800` (or 1920) and a fresh `--out`. The [CompGS input instructions](../extended/COLLECT.md) specify the unpruned checkpoints used for both codebooks.

For physical SH traffic, capture one warmed Forward per variant with Nsight Compute counter access. Use a fresh process for each capture:

```bash
for mode in packed materialized indexed; do
  ncu --profile-from-start off --replay-mode application --cache-control none --clock-control none \
    --metrics dram__bytes_read.sum,dram__bytes_write.sum --page raw --csv \
    --log-file "build/recollect/truck_${mode}.csv" \
    python "$C/ncu_anchor.py" "$mode" truck 800 0
done
```

The native Graphdeco/gsplat comparison uses kernel replay, cache flushing and a separate unprofiled timer. Its counters are sampled on four test views per scene; the [native backend adapters](../collection/backends/adapters/) and [GPU build guide](../COLLECT.md) document the renderer-specific environments. The [tile profiler](../collection/tile_extra/profile_runner.py) runs 16 views for each of 8, 12, 16, 24 and 32 px at widths 800 and 1600. Model checkpoints, images and profiler binaries are supplied by the reader.

To reproduce the five empirical figure PDFs, see the [figure build](../README.md).
