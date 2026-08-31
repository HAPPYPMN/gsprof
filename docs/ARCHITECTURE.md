# Architecture and evidence model

## Two-tier design

```text
backend-specific environment                lightweight synthesis environment
┌─────────────────────────┐                 ┌───────────────────────────────┐
│ repository + checkpoint │                 │ schema validation             │
│ adapter + instrumentation├──CSV/manifest─►│ matched-baseline aggregation  │
│ CUDA events / NCU        │                 │ plotting + provenance catalog │
└─────────────────────────┘                 └───────────────────────────────┘
```

The separation is intentional. CUDA extensions and PyTorch ABIs remain owned
by the backend environment; semantics and provenance are checked after capture.

## `profile` schema

One row represents one method/configuration/view. Counters, tile-list summary
statistics, median/p95 timings, traffic, memory, and quality remain absolute.
Empty values mean unavailable and are never converted to zero.
Important semantic requirements:

- `n_active` must state the implemented activity definition;
- `n_pair` must count materialized Gaussian--tile records, not buffer capacity;
- stage timing and end-to-end timing must state their timing scopes;
- NCU replay timing must not replace normal-run latency;
- quality and memory must use the same frozen input record when compared.

## `matched` schema

One row represents one matched condition. `w_base`, `w_opt`, `t_base`, and
`t_opt` are stored rather than only their ratios. This makes derived workload
reduction, execution speedup, IQR, range, and residual independently auditable.
The `matched_boundary` field is mandatory.

## Evidence level

- `survey-reproduced`: executed by this project with a local artifact locator;
- `paper-reported`: transcribed from a primary paper table or figure;
- `imported`: another traceable source not produced by this survey.

Evidence level is orthogonal to the metric. It must not be inferred from a
method name or from whether a row has many fields.

## What GSProf does not do

- It does not rank raw FPS across GPUs or timing boundaries.
- It does not infer missing counters.
- It does not relabel native backend counters as semantically equivalent.
- It does not install or redistribute third-party repositories or datasets.
- It does not claim causal attribution from correlation or co-reporting alone.
