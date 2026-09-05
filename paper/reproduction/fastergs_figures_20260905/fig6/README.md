# Fig. 6(d) axis and label preview, revision 2

User requested more room near ratio 1 while preserving figure dimensions and
the other panels. This revision changes only panel (d), and remains a preview.
The earlier log-axis preview, all input data, Fig. 8 and live paper files remain
untouched.

Both axes use the identical smooth, monotonic transform
`u = asinh((ratio - 1) / 0.05)`. Tick labels show actual ratios, with ticks at
1, 1.1, 1.5, 2, 4, 8 and 16. This expands the neighborhood of 1 and compresses
larger ratios. It has no axis break, preserves ordering and the y=x reference,
and retains values just below 1 (visible range 0.975--24). The panel explicitly
labels the asinh scale. Distances must not be interpreted as linear or ordinary
log-ratio distances.

All 98 existing condition points, five existing aggregate markers, the single
Faster-GS aggregate marker and their original IQR endpoints are unchanged.
Only axes and annotation placement change. Faster-GS remains an official
testbed ablation, without Morton ordering or split-SH; see the parent README.

The original constrained layout is first regenerated independently for each
output backend. Its exact panel positions are then fixed for the modified
render, avoiding displacement of panels (a)--(c) by wider tick labels.

Validation PASS: PNG 2925 x 741, original PDF MediaBox unchanged, panels (a)--(c)
pixel-identical, original CSV hashes unchanged, invertible strictly monotonic
transform, all condition points in range. Visual inspection confirmed the
near-1 aggregate markers and labels are separated.

Reproduce from workspace root:

```powershell
python experiments/fastergs_profile_20260905/preview_fig6/scripts/build_axis_preview.py
```

Outputs: `figures/fig_runtime_workload_execution_synthesis_5tiles_4x1_r1p3a`
with PNG, PDF and editable SVG extensions. Await author confirmation before
replacing any live paper figure.
