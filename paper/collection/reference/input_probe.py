from pathlib import Path
from types import SimpleNamespace
import sys

sys.path.insert(0, "/data/peiminnan/3dgs-survey-validation/pilot_e0_20260805/workspace")
sys.path.insert(0, "/data/peiminnan/3DGS-Arch/Hardaware/Simulator")

import torch
from e0_runner import build_views
from scene.gaussian_model import GaussianModel

args = SimpleNamespace(
    data_root=Path("/data/peiminnan/3DGS-Arch/data"),
    scene="truck",
    start_view=0,
    views=2,
    width=800,
    height=446,
)
views, test_count = build_views(args, torch)
model = GaussianModel(3)
model.load_ply(
    "/data/peiminnan/3DGS-Arch/model/truck/point_cloud/iteration_30000/point_cloud.ply"
)
print(f"test_count={test_count}")
print(f"n_resident={model.get_xyz.shape[0]}")
print(f"xyz_shape={tuple(model.get_xyz.shape)}")
print(f"features_shape={tuple(model.get_features.shape)}")
print(f"scaling_shape={tuple(model.get_scaling.shape)}")
print(f"rotation_shape={tuple(model.get_rotation.shape)}")
print(f"opacity_shape={tuple(model.get_opacity.shape)}")
print(f"xyz_finite={bool(torch.isfinite(model.get_xyz).all())}")
print(f"scale_min={float(model.get_scaling.min())}")
print(f"scale_max={float(model.get_scaling.max())}")
for view in views:
    print(
        f"view={view.split_index} uid={view.uid} image={view.image_name} "
        f"fov=({view.FoVx},{view.FoVy}) matrix_finite="
        f"{bool(torch.isfinite(view.full_proj_transform).all())}"
    )
