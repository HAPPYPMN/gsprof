import argparse
from pathlib import Path
from types import SimpleNamespace
import sys

run_root = Path("/data/peiminnan/3dgs-survey-validation/pilot_e0_20260805")
sys.path.insert(0, str(run_root / "workspace/build_tile16/lib"))
sys.path.insert(1, str(run_root / "workspace"))
sys.path.insert(2, "/data/peiminnan/3DGS-Arch/Hardaware/Simulator")

import torch
import diff_gaussian_rasterization as raster_module
from e0_runner import build_views, make_inputs
from scene.gaussian_model import GaussianModel
from utils.sh_utils import eval_sh

parser = argparse.ArgumentParser()
parser.add_argument("--precompute-sh", action="store_true")
parser.add_argument("--precompute-cov", action="store_true")
args = parser.parse_args()

view_args = SimpleNamespace(
    data_root=Path("/data/peiminnan/3DGS-Arch/data"),
    scene="truck",
    start_view=0,
    views=1,
    width=800,
    height=446,
)
views, _ = build_views(view_args, torch)
model = GaussianModel(3)
model.load_ply(
    "/data/peiminnan/3DGS-Arch/model/truck/point_cloud/iteration_30000/point_cloud.ply"
)
inputs = make_inputs(views[0], model, torch, raster_module, debug=True)

if args.precompute_sh:
    shs_view = model.get_features.transpose(1, 2).reshape(-1, 3, 16)
    directions = model.get_xyz - views[0].camera_center.unsqueeze(0)
    directions = directions / directions.norm(dim=1, keepdim=True)
    inputs["colors_precomp"] = torch.clamp_min(
        eval_sh(3, shs_view, directions) + 0.5, 0.0
    )
    inputs["sh"] = torch.Tensor([])

if args.precompute_cov:
    inputs["cov3Ds_precomp"] = model.get_covariance(1.0)
    inputs["scales"] = torch.Tensor([])
    inputs["rotations"] = torch.Tensor([])

with torch.no_grad():
    result = raster_module.rasterize_gaussians_instrumented(
        **inputs,
        collect_counts=False,
        collect_timing=False,
    )
    torch.cuda.synchronize()

print(
    f"PASS precompute_sh={args.precompute_sh} "
    f"precompute_cov={args.precompute_cov} n_pair={result[0]} "
    f"active={int((result[2] > 0).sum())}"
)
