# Bundled scene/checkpoint loader

This is a source snapshot taken from the reference collector's working tree,
including scene-loading modules and their imported utility dependencies. The historical
3DGS-Arch repository is not publicly accessible; it is not a download
dependency. Set `--code-root` to this directory and `--ssim-source` to
`utils/loss_utils.py` here. SOURCE_SHA256.json identifies this released snapshot.
The loss-utils bytes match the original runs' ssim_source_sha256.

The old run manifests record the repository HEAD but not individual loader
hashes. Two eagerly imported helpers, `camera_utils.py` and `bb_utils.py`,
contain working-tree changes relative to that HEAD; WORKTREE.diff retains
them. The collector builds its own cameras and does not call the modified
`loadCam`/bounding-box helpers. Do not treat these newly captured hashes as
historically recorded per-file hashes. The public collection smoke test
checks the released loader against the original Truck-view counters.

Only scene/PLY/camera loading modules and their imports are included. No
hardware simulator, checkpoint or scene images are included. GPU collection
still needs the documented public dataset/model and PyTorch environment.
Imports require numpy, Pillow, plyfile and torch; LPIPS is needed for the
reference collector's optional/recorded quality step.

Graphdeco-derived files retain their notices and the Gaussian-Splatting
research/non-commercial LICENSE.md. The historical repository's author MIT
notice is also retained as ARCH-MIT-LICENSE; it does not supersede the
upstream license for derived code.
