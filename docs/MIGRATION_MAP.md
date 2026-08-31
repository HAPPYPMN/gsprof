# Existing profiling migration map

| Existing evidence package | What is reusable | GSProf path | Readiness |
|---|---|---|---|
| `3dgs_workload_validation` | `N_active`, `N_pair`, `N_eval`, `N_blend`, six stage times, E2E, memory, quality | `normalize --kind workload-3090` | Ready |
| `gpu_runtime_profiling/tile_distribution` | Exact per-tile list arrays and tile 8/16/32 paired analysis | catalogued; native specialist analyzer retained | Ready, no generic array schema yet |
| `gpu_runtime_profiling/localgs_*` | Same-source bracket timing, pair counts, quality, drift | `normalize --kind localgs-matched` | Ready |
| `fig8_same_input_backends` | Five backend counters, NCU stages/traffic, E2E, VRAM, quality | `normalize --kind same-input-backends` | Ready |
| `gpu_runtime_profiling/runtime_synthesis` | 98 matched conditions from five works | `normalize --kind runtime-synthesis` | Ready |
| `quantitative_synthesis` | Literature results, reporting audit, accelerator points | catalogued as external audit/synthesis | Kept outside device-profile schema |

## Why some existing scripts remain outside `src/gsprof`

Collectors that import Graphdeco, gsplat, FlashGS, StopThePop, Speedy-Splat, or
Local-GS are environment-specific and already preserve pinned source patches
and manifests. Copying them into the lightweight package would obscure their
source ownership and produce an installation promise the project cannot meet.
GSProf integrates their outputs and publishes the adapter contract; a future
release can add thin backend plugins once licensing and CI hardware are ready.

## Recommended next open-source milestones

1. Freeze a public model/camera mini-pack whose redistribution terms permit it.
2. Move each mature backend adapter into a separately installable plugin with
   a tested environment lock file.
3. Add a native tile-list distribution schema for exact per-tile arrays.
4. Add training/backward records for gradient updates and atomics.
5. Establish GPU CI or a documented nightly runner; CPU CI can already validate
   schemas, aggregation, provenance, and deterministic plotting inputs.

