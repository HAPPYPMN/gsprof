# Profiling input map

| Existing package | Measurements | GSProf command | Status |
|---|---|---|---|
| `3dgs_workload_validation` | workload counters, Projection/Sorting/Blending timing, end-to-end time, memory, quality | `normalize --kind workload-3090` | Ready |
| `gpu_runtime_profiling/tile_distribution` | exact per-tile lists and tile-size comparisons | catalog entry; native analyzer retained | Ready |
| `gpu_runtime_profiling/localgs_*` | matched `N_pair`, Forward time, quality | `normalize --kind localgs-matched` | Ready |
| `fig8_same_input_backends` | five backend counters, stage timing, traffic, end-to-end time, memory, quality | `normalize --kind same-input-backends` | Ready |
| `gpu_runtime_profiling/runtime_synthesis` | 98 matched conditions from five methods | `normalize --kind runtime-synthesis` | Ready |

Backend collectors remain in their native repositories because they depend on
specific CUDA extensions, PyTorch versions, model formats, and environment
locks. GSProf provides the shared record format and adapter contract.

Useful extensions include backend-specific adapter packages, public model and
camera fixtures, exact per-tile array records, and additional Backward-stage
measurements.
