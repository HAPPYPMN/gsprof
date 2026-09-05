# Counter observation sites

The five-count conceptual chain does not imply that all counts are available
from all backends. Empty fields mean unavailable. Instrumentation belongs to
the pinned source/version below, not to every implementation of a method.

## Active set versus projection input

In the controlled measurements, `N_active` is **post-projection**: the distinct
Gaussians retained after visibility and projected-footprint acceptance and
producing at least one materialized Gaussian–tile association. It is not the
number of inputs submitted to Projection. Rejected inputs can still incur
visibility, covariance, SH or projection work. `N_pair` is the actual list
length, not allocated capacity or a bounding-box upper bound.

| Backend | `N_active` observation | `N_pair` observation | Collector |
|---|---|---|---|
| Reference, Figures 6(a–c)/7 | active flag after nonempty projected tile rectangle; checked against `radii > 0` | final prefix-sum / native `num_rendered` | `collection/reference/profile_runner.py:392–402` |
| Graphdeco | `count(output[2] > 0)` from accepted preprocess radii | native output[0], final materialized record count | `collection/backends/adapters/graphdeco_probe.py:46–52` |
| gsplat | `count(meta.tiles_per_gauss > 0)` in the packed output | `len(meta.isect_ids)` | `collection/backends/adapters/gsplat_r2.py:35–36` |
| FlashGS | unique IDs in `values_unsorted[:pairs]` | native offset / actual emitted records | `collection/backends/adapters/flashgs_probe.py:185` |
| StopThePop | `count(radii > 0)` in the measured GLOBAL configuration | native `num_rendered` | `collection/backends/adapters/stopthepop_r2.py:10` |
| Speedy-Splat | `count(radii > 0)` | native `num_rendered` | `collection/backends/adapters/speedy_r2.py:10` |
| Faster-GS | unique IDs in the selected final uint ID buffer, respecting 128-byte alignment and the returned selector | returned final materialized list length | `collection/fastergs/fig8/probe.py::active_ids` |

Backends retain their culling, footprint and intersection rules. A common
observable does not establish identical rendering semantics or candidate sets.
Figure 6's Faster-GS ablation records pair counts; it does not infer unmeasured
pixel evaluation or gradient-update counts.

## Reference CUDA sites

The exact five tile variants are in `collection/reference/instrumented_tile*`.
Their source hashes are checked against the original run manifests. For tile16:

- `cuda_rasterizer/forward.cu`: radii starts at zero (line192) and is populated
  only after the projected tile rectangle is nonempty (around lines246–262).
  The corresponding active flag is reduced by `profile_runner.py`.
- `N_candidate`: `contributor++` in the pixel traversal loop, line345.
- `N_eval`: `eval_count++`, line355, after the positive-power rejection and
  immediately before the exponential/alpha calculation. This is an executed
  response count; it does not include every earlier coverage/power test.
- `N_blend`: `blend_count++`, line371, after contribution and termination
  checks, before the accepted contribution is accumulated. The three pixel
  counters are exported at lines391–395 and summed over valid image pixels.
- `N_resident`: the number of model Gaussians loaded into the measured rendering
  pool, not every Gaussian potentially available in external storage.
- `N_nearpass`: reference near-plane acceptance (`p_view.z > 0.2`), not a
  full six-plane frustum counter. `N_frustum` remains unavailable.

The rasterizer, headers and binding changes are supplied together, so the
counter insertion can be inspected and rebuilt rather than inferred from a CSV.

## Timing and traffic

`profile_runner.py:370–402` performs a count pass, lines423–428 obtain the
native stage-event vector, and lines435–453 independently time an ordinary
complete rendering call. These are different calls even when stored in one
repeat row. `rasterizer_impl.cu:260–410` brackets the six native operations.

Projection = preprocess. Sorting = association prefix scan + record/key
materialization + radix sort + tile-range construction. Blending = pixel
traversal, response/alpha, contribution checks, accumulation and termination.
Sum operation times **within each repeat**, then compute stage medians.
The native `sort_ms` field alone is a sorting-kernel timer. In particular,
Figure 7 uses that original field; `validation/reference_profiles.csv` also
provides complete canonical Sorting timing without changing that figure.

Figure 8 uses unprofiled native-call Forward timings and separate NCU captures.
Its `data/canonical_kernel_mapping.csv` assigns each of 532 launches exactly
once. FlashGS and Faster-GS fused Projection+Sorting remain joint. Framework
helpers stay explicit. Stage medians are normalized by their sum only to draw
the composition panel; this sum is not Forward time.

DRAM read/write bytes are NCU replay counters under the recorded cache/clock
controls, not PCIe bytes or guaranteed warm-cache sustained traffic. Peak
allocated bytes are capacity, not transferred bytes. Backward is gradient
computation/reduction; optimizer, densification and pruning belong to Update.
No such operations are timed by the Figure 8 native Forward comparison.
