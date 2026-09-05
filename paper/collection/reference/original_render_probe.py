from pathlib import Path
from types import SimpleNamespace
import sys

runtime = "/data/peiminnan/3dgs-survey-validation/pilot_e0_20260805/workspace/original_runtime"
sys.path.insert(0, runtime)
sys.path.insert(1, "/data/peiminnan/3dgs-survey-validation/pilot_e0_20260805/workspace")
sys.path.insert(2, "/data/peiminnan/3DGS-Arch/Hardaware/Simulator")

import torch
import diff_gaussian_rasterization as raster_module
from e0_runner import build_views, make_inputs
from scene.gaussian_model import GaussianModel

args = SimpleNamespace(
    data_root=Path("/data/peiminnan/3DGS-Arch/data"),
    scene="truck",
    start_view=0,
    views=1,
    width=800,
    height=446,
)
views, _ = build_views(args, torch)
model = GaussianModel(3)
model.load_ply(
    "/data/peiminnan/3DGS-Arch/model/truck/point_cloud/iteration_30000/point_cloud.ply"
)
inputs = make_inputs(views[0], model, torch, raster_module)
rasterizer = raster_module.GaussianRasterizer(inputs["raster_settings"])
with torch.no_grad():
    color, radii = rasterizer(
        means3D=inputs["means3D"],
        means2D=torch.zeros_like(inputs["means3D"]),
        shs=inputs["sh"],
        colors_precomp=None,
        opacities=inputs["opacities"],
        scales=inputs["scales"],
        rotations=inputs["rotations"],
        cov3D_precomp=None,
    )
    torch.cuda.synchronize()
print(f"module={raster_module._C.__file__}")
print(f"render_shape={tuple(color.shape)}")
print(f"active={int((radii > 0).sum())}")
print(f"finite={bool(torch.isfinite(color).all())}")
