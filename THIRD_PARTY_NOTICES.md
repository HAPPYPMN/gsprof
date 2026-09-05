# Third-party software and data

GSProf toolkit code is MIT licensed. This does not relicense bundled upstream
or derived collection code, research inputs or fonts.

- `paper/collection/reference/instrumented_tile*/` contains a modified Graphdeco
  rasterizer under the Gaussian-Splatting research/non-commercial license.
  Every source variant retains its complete `LICENSE.md` and source notices.
- Shared `paper/collection/reference/third_party/glm/` retains `copying.txt`;
  `stbi_image_write.h` contains its own license. These dependencies are copied
  into an isolated build directory when compiling a reference variant.
- Patches/adapters for upstream renderers retain applicable upstream terms;
  consult the commit-pinned repositories in `paper/BACKENDS.json`. They do not
  grant broader rights in an upstream work. Upstream repositories must be
  obtained separately for GPU recollection.
- The modified FlashGS render source and bounds patch retain the original
  InternLandMark MIT notice in `paper/collection/backends/patches/FlashGS-LICENSE`.
- Dataset images, camera reconstruction files, pretrained model binaries,
  commercial fonts, CUDA/NCU binaries and full paper PDFs are not redistributed.
  Public acquisition sources and model fingerprints are in `paper/INPUTS.md`.
- Literature CSVs contain extracted numerical evidence and primary locators,
  not copies of the original articles. Original measured records and plots
  are supplied as the authors' research artifact.

The bundled reference loader retains its Graphdeco-derived research license
and the historical authors' MIT attribution under
`paper/collection/reference/loader/`. The historical repository is not a
public recollection dependency.
