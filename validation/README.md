# v0.3.0 real-record validation

`report.json` records the source SHA-256 values and operation partition.
`reference_profiles.csv` contains 320 views from 20 runs, with 30 measured
repetitions per view (9,600 repetitions). The four Sorting operation times are
summed within each repetition, then reduced to a median and p95. In 319 views
the median differs from the sum of component medians; the largest difference
is 0.0028160512447357178 ms. Forward remains the independent complete-call timer.

`backend_profiles.csv` contains 20 backend/view records. `ncu_launch_mapping.csv`
retains all 444 captured launch identities, native names, durations, and traffic
values while changing only their stage bucket. Replay stage buckets, joint
measurements, and unassigned helpers form a disjoint partition. The separate
radix-sort subtotal is a subset, not another term in that partition.

`reference_scene_summary.csv` takes the median of the 80 per-view/configuration
medians per scene. These descriptive summaries do not constitute matched
speedup comparisons. `backend_replay_mean.csv` averages each disjoint bucket
over four views, preserving additivity for the stacked plot. Neither plot
constructs Forward from component timings.

`matched_aggregate.csv` retains the existing arithmetic for 98 matched
conditions and five methods. Stage-boundary changes do not change the recorded
complete-call matched comparisons.

Source code inspected via the existing SSH connection on 2026-09-05:

All 20 reference `timing_raw.csv` files were also hashed on the original server;
every SHA-256 matched its local source in `report.json`. A clean v0.2.0
normalization run was compared with v0.3.0: all 340 record identities,
workload counters, quality and memory fields were preserved, Forward medians
were numerically identical, and all 98 matched conditions and five matched
aggregates were unchanged apart from the explicit CSV schema version.

- FlashGS `csrc/cuda_rasterizer/preprocess.cu`, SHA-256
  `c920f09cc557f8c90462add85ba42f26afcc348ab7ea59f9bca6e714d7f115e2`:
  `preprocessCUDA` writes unsorted keys and values (lines 330--332 and 395--406).
  This measured kernel is retained as joint Projection + Sorting.
- StopThePop `cuda_rasterizer/forward.cu`, SHA-256
  `6f6ed38cc57ab9237215c70fa00a03b23829bff737fb0b24fcd329c3b538be9c`:
  the captured `renderCUDA<3,false>` is the global-sort rendering path
  (lines 388--390); it is not the separately named per-pixel/hierarchical
  sorting kernels. The mapping is limited to these captured launches.
- gsplat's shared CUB scan symbols are conservatively unassigned because this
  capture contains both packed-projection and association construction work.
  No duration is allocated by estimation.

Rebuild with `python scripts/validate_real_records.py --repo-root PATH` using
the survey's original artifact tree. Raw inputs remain there unchanged;
this release includes derived records and their checksums, not models or
datasets. Regenerate the standalone SVG/PNG/PDF plots with
`python scripts/plot_stage_validation.py` after installing the `plots` extra.
No manuscript source, data, or figure is written by either command.
