# Architecture and data model

## Two-tier workflow

```text
backend environment                         portable GSProf environment
┌─────────────────────────┐                 ┌───────────────────────────────┐
│ repository + checkpoint │                 │ schema validation             │
│ adapter + instrumentation├──CSV/manifest─►│ matched-condition aggregation │
│ CUDA events / NCU        │                 │ source catalog               │
└─────────────────────────┘                 └───────────────────────────────┘
```

Backend adapters run with the repository, CUDA, PyTorch, model, and dataset
versions required by each implementation. GSProf consumes their records in a
small standard-library-only environment.

## Canonical stages

The rendering path retains three stages; training adds Backward and Update:

| Stage | Main computation | Representative work |
|---|---|---|
| Projection | visibility checks, projection, attribute and footprint computation | `N_active`, footprints |
| Sorting | association prefix scan, record/key generation, ordering, tile-range construction | `N_pair`, ordered Gaussian--tile records |
| Blending | candidate traversal, response/alpha, contribution checks, color accumulation, early termination | `N_candidate`, `N_eval`, `N_blend` |
| Backward | gradient computation and reduction | gradients |
| Update | optimizer, densification, pruning | parameters and density-control state |

Forward is independently timed around the complete Projection--Sorting--Blending
render call. It is not reconstructed by adding stage times. Association prefix
scan and materialization are Sorting operations.

## `profile` schema

One row represents one method, configuration, and view. Workload counters,
canonical stage timing, end-to-end timing, traffic, memory, and quality remain
absolute measurements. Empty fields represent unavailable measurements.

Important field semantics:

- `n_active` follows the activity definition recorded by the backend. In the
  published controlled profiles it is the post-projection, pair-producing
  Gaussian set, not the inputs submitted to Projection; exact observation
  sites are in [COUNTERS.md](../paper/COUNTERS.md);
- `n_pair` counts materialized Gaussian--tile records;
- `projection_ms`, `sorting_ms`, `blending_ms`, and `backward_ms` use the stage
  mapping recorded in `stage_timing_scope`;
- NCU kernel replay and normal-run end-to-end latency retain separate scopes;
- quality and memory values retain the input record used for their measurement.

### Schema 3.0 timing fields (milliseconds)

| Field | Meaning |
|---|---|
| `projection_ms`, `sorting_ms`, `blending_ms` | Complete instrumented stage median; reference native operations partitioned exactly once |
| `backward_ms`, `update_ms` | Separate gradient/reduction and optimizer/density-control medians, unavailable in the forward-only records |
| `e2e_ms` | Independent complete-call median, with boundary in `timing_scope` |
| `sort_kernel_ms` | Native sort-operation median; excludes scan, record generation, and ranges |
| `sorting_component_medians_sum_ms` | Sum of four native operation medians, explicitly **not** a stage median |
| `*_p95_ms` | Linear-interpolated 95th percentile at index `(n-1)*0.95`, after each repetition's stage sum |
| `timing_aggregation`, `raw_timing_source` | Reduction order and source of repetitions or launch records |
| `ncu_projection_ms`, `ncu_sorting_ms`, `ncu_blending_ms` | Sum of recognized replay kernels for the named stage; excludes joint/unassigned kernels and launch gaps, not full-stage elapsed timing |
| `ncu_projection_sorting_joint_ms` | Fused preprocessing plus association work (FlashGS and Faster-GS in the paper bundle); no estimated split |
| `ncu_unassigned_ms` | Unassigned replay helpers; the paper bundle uses the source-informed, per-launch `canonical_kernel_mapping.csv`, while the legacy name-only adapter leaves ambiguous helpers unassigned |
| `ncu_sort_kernel_ms` | Radix-sort replay kernels only; subset of `ncu_sorting_ms`, never added again |
| `ncu_kernel_sum_ms` | Sum of disjoint replay buckets; never used as Forward latency |

The reference partition is `Projection=preprocess`,
`Sorting=pair_scan+pair_materialize+sort+range`, `Blending=raster`.
With raw records the converter validates unique, contiguous repeat IDs and the
reported repeat count, sums each stage per repeat, then takes its median/p95.
It verifies the original independent Forward median and the raw stage sum.
Without raw records the complete Sorting median/p95 remain empty.

The same-input converter rebuilds replay buckets from each launch rather than
relabeling the old preprocessing/binning and rasterization buckets. In
particular, tile-range construction moves to Sorting. FlashGS preprocessing
retains its joint scope. Unresolved helpers remain unassigned, without
estimation. Every launch is counted once; raw names, totals, and sources survive
in the validation evidence. Standalone normal-run stage fields remain empty.

Schema 2.0 files are not silently reinterpreted as 3.0. Re-normalize their native
inputs with v0.3.0; keep previous files for provenance. Package version and CSV
schema version are distinct. Original operation summaries remain read-only.

## `matched` schema

One row represents one matched condition. `w_base`, `w_opt`, `t_base`, and
`t_opt` retain the original workload and timing values. The aggregator derives
workload reduction, execution speedup, quartiles, ranges, and their residual.
`matched_boundary` records the shared input and measurement scope.

## Source type

- `survey-reproduced`: measurements collected by the survey artifact;
- `paper-reported`: values transcribed from a cited publication;
- `imported`: records provided by another named source.

The source type is stored independently of the metric and method name.
