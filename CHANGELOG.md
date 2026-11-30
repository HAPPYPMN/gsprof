# Changelog

## 0.5.1

- Pin the Linux CI runner to Ubuntu 24.04 for Python 3.9, 3.11 and 3.12. Exercise the installed analyzer from the checkout root.

## 0.5.0

- Add CPU reconstruction of the full-SH3 ablation, per-pose latency and memory, 120 Hz frame budgets, photo-anchor gates, CompGS decoding, near-plane diagnostics, and matched-backend quality.
- Publish the measurement records, GPU collectors and an Nsight Systems SQLite-to-kernel exporter. Keep the original v0.4.1 figure and NCU records and schema 3.0.

## 0.4.1

- Bundle the exact reference scene/checkpoint loader and SSIM source, source hashes and original licenses, removing a non-public historical repository from GPU recollection instructions.
- Preserve all measurement records, plots and older tags, including v0.4.0.

## 0.4.0

- Publish the current paper evidence bundle: six backends, Faster-GS matched records, raw repeats/NCU records, collection source and commits, and all five empirical figure inputs/commands.
- Add an offline rebuild and hash/record/figure checks; preserve the approved figure pixels and dimensions.
- Publish the 62-paper evidence matrix, primary locators, applicability rules and exact denominators.
- Document the actual post-projection N_active observation and keep native sort-only, complete Sorting and fused replay scopes distinct.
- Retain schema 3.0 and all older tags. New package version does not change measurement values.

## 0.3.0

- Keep Projection–Sorting–Blending as the three forward stages. Move reference
  association scan and record materialization into Sorting; keep gradient work
  in Backward and optimizer/density-control work in Update.
- Compute complete reference stage median/p95 from per-repeat sums. Preserve
  independent Forward timing and distinguish the native sort-only timer.
- Introduce schema 3.0: distinguish complete stage timing, sums of component
  medians, and replay kernel buckets. Leave unavailable stages empty.
- Reclassify existing NCU launch records, including tile ranges in Sorting and
  fused FlashGS preprocessing/materialization in a joint scope. Preserve
  unassigned helpers and verify launch-duration conservation.
- Add reproducible validation statistics and separate reference/replay plots
  using 9,600 existing timing repetitions and 444 captured kernel launches.
- Preserve original raw measurements, matched-condition arithmetic, and the
  previous v0.2.0 release/tag. No renderer rerun or new performance claim.
