# Original v0.5.1 measurement suite

For the current paper tables, use the [matched suite](../matched/README.md).

From a checkout of GSProf v0.5.1, install the analyzer and run it from the repository root:

```bash
python -m pip install -e .
gsprof analyze
```

Python 3.9+ suffices. The default reads the real RTX 3090 measurements under `paper/extended/records` and writes CSVs under `build/extended`. A complete run reports 40 trajectory summaries, 24 anchor SH3 summaries and 120 kernel replays. See [GPU recollection](COLLECT.md) to collect your own records.

| Paper result | Output under `build/extended` | How to read it |
|---|---|---|
| Table 5, SH3 layout ablation | `sh3_layouts.csv` | Per configuration: trajectory P95 and maximum total allocator peak, median per-call gather and shading times from replays, and SH-array share from separately timed Forward calls |
| Original five-anchor frame budgets | `frame_budgets.csv` | Deadline misses out of 97 poses and passing photos out of five, by mode |
| S4 trajectory distributions and memory | `trajectory.csv`, `parity.csv` | P50/P95/P99, median temporary increment (MiB), maximum total allocated (GiB), and full-route RGB parity |
| S4 anchor timing and stages | `anchor_sh3.csv`, `kernel_replays.csv` | Three layouts at anchor zero and all five replays per layout. Each replay sums kernel times within each stage before aggregating over calls. SH gather is a subset of gather |
| S4 CompGS lifecycle | `compgs.csv` | Disk, indexed GPU tensor and expanded tensor bytes in decimal MB, with separate decode-once and decode-per-frame timings |
| S4 earlier timing study and reference diagnostics | `archived_trajectory.csv`, `graphdeco_stage_replay.csv` | Seven-mode repeat study, nine-pose temporary samples, and original reference-stage diagnostics (including Truck 1920 pose 60) |
| Section 7 near-plane check | `near_plane.csv` | Mean absolute RGB difference against Graphdeco for the same pose at near planes 0.01 and 0.2 |
| S3 matched-backend checks | `backend_quality.csv` | Across the four matched views per backend: allocator peak median/min/max and maximum absolute quality-score differences from Graphdeco. Uses the existing `paper/data/same_input_backend_per_view.csv` |

For example, select DrJohnson at width 800 in `trajectory.csv`. Indexed shading has P95 8.034 ms and still misses four deadlines at 120 Hz. To evaluate a different budget, use `gsprof analyze --hz 90 --output build/90hz`.

## Measurement boundaries

- Timing uses the median of three unprofiled complete Forward calls for each pose. Quantiles use linear interpolation across the 97 medians. A miss strictly exceeds 1000/Hz milliseconds.
- Quality uses photographs at poses 0, 24, 48, 72 and 96. Relative to packed at the same photo, all three gates must pass: PSNR loss ≤0.2 dB, SSIM loss ≤0.005, LPIPS increase ≤0.01. Interpolated poses contribute to timing only for this gate.
- Packed, dense and indexed use full SH3. Clip uses a 2 px radius threshold and clip+indexed combines both changes. The five-mode memory runs reset the allocator peak immediately before each call. The earlier run sampled temporary memory on nine poses.
- In the anchor ablation, P is packed, M materializes the coefficient array and runs the same fused shading kernel as I, and I reads resident coefficients by index. The SH-array share is `100*(median(M)-median(I))/(median(P)-median(I))` from 30 normal calls per variant. The replay CSVs contain kernel intervals, not frame latency. A zero denominator leaves the share empty.
- New memory values are PyTorch allocator measurements. Physical DRAM traffic in Fig. 8 remains tied to the original NCU captures in the [six-backend bundle](../README.md).

## Analyze measured runs

Use `gsprof analyze --input PATH --output DEST`. The directory name of each case is `<scene>_<width>`. One case suffices. The analyzer validates the recorded protocol grid, rejects duplicate or missing calls, and checks that compared photos match. Use a separate output directory for each dataset.

```text
PATH/
  cases/truck_800/
    timing.csv  quality.csv  memory.csv
    geometry.csv  parity.csv           # optional full-route matched parity
    trace/                             # optional SH3 replay and normal anchor calls
      kernels.csv  anchor_e2e.csv  anchor_parity.csv
    earlier/                           # optional seven-mode run
      timing.csv  quality.csv  graph_counts.csv
  compgs/4k/                           # optional, one directory per checkpoint
    timing.csv  quality.csv  manifest.json
  near_plane/truck.csv                 # optional, one file per scene
```

The CSV headers in [records](records) are the input contract. The bundled kernel CSVs retain the mode, repetition, NVTX phase, kernel name, launch shape and duration for each correlated launch. Use `gsprof nsys-events --input capture.sqlite --output kernels.csv` for a new SQLite export. Supply an additional six-backend per-view CSV with `--backends FILE` when working outside the paper bundle.
