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

The profile schema uses four stage names:

| Stage | Main computation | Representative work |
|---|---|---|
| Projection | 3D-to-2D transformation, visibility tests, association generation | `N_active`, `N_pair` |
| Sorting | key generation, ordering, and tile-range construction | ordered Gaussian--tile records |
| Blending | per-pixel Gaussian evaluation and alpha compositing | `N_candidate`, `N_eval`, `N_blend` |
| Backward | gradient propagation and accumulation | gradients, optimizer and update state |

Forward is the complete Projection--Sorting--Blending path. Association and
organization remain operation or mechanism names.

## `profile` schema

One row represents one method, configuration, and view. Workload counters,
canonical stage timing, end-to-end timing, traffic, memory, and quality remain
absolute measurements. Empty fields represent unavailable measurements.

Important field semantics:

- `n_active` follows the activity definition recorded by the backend;
- `n_pair` counts materialized Gaussian--tile records;
- `projection_ms`, `sorting_ms`, `blending_ms`, and `backward_ms` use the stage
  mapping recorded in `stage_timing_scope`;
- NCU kernel replay and normal-run end-to-end latency retain separate scopes;
- quality and memory values retain the input record used for their measurement.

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
