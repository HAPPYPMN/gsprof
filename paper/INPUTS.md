# External inputs for GPU recollection

Offline record validation and the five figure builds require no dataset,
checkpoint, CUDA installation or private checkout.

To recollect, obtain the original public scenes and pretrained checkpoints
through the [official Graphdeco data and evaluation instructions](https://github.com/graphdeco-inria/gaussian-splatting#evaluation)
and the [authors' pretrained model archive](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/pretrained/models.zip).
The reference study uses Bicycle, Bonsai, Truck and DrJohnson; the per-run
manifests specify iteration, ordered test indices, resolution, background,
model size and model SHA256. Do not substitute a newly trained checkpoint
and describe it as the same input.

[MODEL_INPUTS.csv](MODEL_INPUTS.csv) lists the eight measured scene/checkpoint
identities (7K and 30K). After extraction, compare each PLY's byte size and
SHA256, e.g. `sha256sum MODEL_ROOT/truck/point_cloud/iteration_30000/point_cloud.ply`.
The public archive's contents may change; a mismatch must be reported, not
silently accepted. Dataset/model redistribution terms remain the authors'.

The scene loader also needs the original COLMAP cameras, image names and
images, using the original evaluation split. These assets and large model
binaries are external dependencies. Original selected camera/image names and
available image/tensor hashes are retained in the raw manifests and per-view
records. No absent hash is inferred. Thus the package closes **offline figure
and recorded-evidence reconstruction**; fresh GPU recollection additionally
requires acquiring and matching these inputs and the recorded environment.

The original reference loader came from the historical 3DGS-Arch commit
`d795607a0495056046a802e4f89f9f9caba67fe9`, `Hardaware/Simulator`.
That repository is not publicly accessible. A snapshot of its required scene-loader
modules, imported utilities, SSIM implementation, source hashes and licenses
are bundled in [collection/reference/loader](collection/reference/loader).
The loader README records the working-tree changes and historical hash limit.
No access to that historical repository is required. Exact instrumented
rasterizer sources are also bundled and checked against original run hashes.
The six other backends use the public repositories/commits in BACKENDS.json.
