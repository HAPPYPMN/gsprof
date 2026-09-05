#!/usr/bin/env python3
"""Lightweight structural statistics probe for 3DGS dataflow modeling.

This probe intentionally avoids final RGB rendering. It extracts the structural
sets needed by the TCAD redundancy model:

    G_pre -> E_geom -> E_alpha(approx) -> E_eff(approx)

For each view it computes:
  - total / frustum / screen-valid Gaussian counts
  - per-Gaussian AABB tile coverage k_g
  - geometric edge count sum_g k_g
  - continuous alpha-valid ellipse area approximation
  - AABB candidate pixel-area approximation
  - optional tile/block-center alpha and T early-termination pass
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Iterable


def _insert_repo_paths(repo_root: Path) -> None:
    sim_root = repo_root / "Hardaware" / "Simulator"
    for path in (sim_root, repo_root):
        text = str(path)
        if text not in sys.path:
            sys.path.insert(0, text)


def _quantile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    xs = sorted(values)
    pos = (len(xs) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(xs[lo])
    frac = pos - lo
    return float(xs[lo] * (1.0 - frac) + xs[hi] * frac)


def _hist_buckets(values: Iterable[float]) -> dict[str, int]:
    buckets = {
        "k_eq_1": 0,
        "k_2_4": 0,
        "k_5_16": 0,
        "k_17_64": 0,
        "k_gt_64": 0,
    }
    for value in values:
        if value <= 1:
            buckets["k_eq_1"] += 1
        elif value <= 4:
            buckets["k_2_4"] += 1
        elif value <= 16:
            buckets["k_5_16"] += 1
        elif value <= 64:
            buckets["k_17_64"] += 1
        else:
            buckets["k_gt_64"] += 1
    return buckets


def _finite_sum(tensor):
    import torch

    values = tensor[torch.isfinite(tensor)]
    if values.numel() == 0:
        return 0.0
    return float(values.sum().item())


def _tile_center_transmittance_pass(
    *,
    rect_min,
    rect_max,
    means2d,
    conic,
    opacity,
    depths,
    grid_x: int,
    grid_y: int,
    tile_size: int,
    tau_alpha: float,
    tau_t: float,
    max_edges: int,
    torch,
) -> dict[str, float]:
    """Approximate E_alpha -> E_eff at tile-center granularity.

    This pass does not render RGB. It treats each Gaussian-tile pair as one
    structural edge, evaluates alpha at the tile center, and updates one
    transmittance value per tile in front-to-back order.

    The result is intentionally a coarse structural statistic, not a pixel-exact
    quality metric.
    """
    coverage = (
        (rect_max[:, 0] - rect_min[:, 0]).clamp(min=0)
        * (rect_max[:, 1] - rect_min[:, 1]).clamp(min=0)
    )
    edge_count = int(coverage.sum().item())
    if edge_count > max_edges:
        return {
            "tpass_skipped": 1,
            "tpass_skip_reason": f"edge_count>{max_edges}",
            "tpass_e_geom_edges": edge_count,
        }

    tile_lists: list[list[int]] = [[] for _ in range(grid_x * grid_y)]
    rect_min_cpu = rect_min.detach().cpu().tolist()
    rect_max_cpu = rect_max.detach().cpu().tolist()
    for gid, (lo, hi) in enumerate(zip(rect_min_cpu, rect_max_cpu)):
        x0, y0 = int(lo[0]), int(lo[1])
        x1, y1 = int(hi[0]), int(hi[1])
        for ty in range(y0, y1):
            base = ty * grid_x
            for tx in range(x0, x1):
                tile_lists[base + tx].append(gid)

    depths_cpu = depths.detach().cpu()
    means_cpu = means2d.detach().cpu()
    conic_cpu = conic.detach().cpu()
    opacity_cpu = opacity.detach().cpu().reshape(-1)

    e_alpha = 0
    e_eff = 0
    e_t_dead_alpha = 0
    terminated_tiles = 0
    final_t_sum = 0.0
    nonempty_tiles = 0

    for tile_id, candidates in enumerate(tile_lists):
        if not candidates:
            final_t_sum += 1.0
            continue
        nonempty_tiles += 1
        tx = tile_id % grid_x
        ty = tile_id // grid_x
        px = (tx + 0.5) * tile_size
        py = (ty + 0.5) * tile_size
        idx = torch.tensor(candidates, dtype=torch.long, device="cpu")
        order = torch.argsort(depths_cpu[idx])
        idx = idx[order]

        dx = px - means_cpu[idx, 0]
        dy = py - means_cpu[idx, 1]
        con = conic_cpu[idx]
        exponent = -0.5 * (
            dx * dx * con[:, 0]
            + 2.0 * dx * dy * con[:, 1]
            + dy * dy * con[:, 2]
        )
        alpha = (opacity_cpu[idx] * torch.exp(exponent)).clamp(max=0.99)
        alpha_valid = alpha >= tau_alpha
        alpha_valid_count = int(alpha_valid.sum().item())
        e_alpha += alpha_valid_count
        if alpha_valid_count == 0:
            final_t_sum += 1.0
            continue

        # T before each Gaussian: exclusive prefix product of (1-alpha).
        one_minus = 1.0 - alpha
        inclusive = torch.cumprod(one_minus, dim=0)
        t_before = torch.roll(inclusive, shifts=1, dims=0)
        t_before[0] = 1.0
        eff_mask = alpha_valid & (t_before >= tau_t)
        eff_count = int(eff_mask.sum().item())
        e_eff += eff_count
        e_t_dead_alpha += alpha_valid_count - eff_count
        final_t = float(inclusive[-1].item())
        if final_t < tau_t:
            terminated_tiles += 1
        final_t_sum += final_t

    return {
        "tpass_skipped": 0,
        "tpass_e_geom_edges": edge_count,
        "tpass_e_alpha_tile_center": e_alpha,
        "tpass_e_eff_tile_center": e_eff,
        "tpass_e_t_dead_alpha": e_t_dead_alpha,
        "tpass_mu_tile_center": e_alpha / edge_count if edge_count else 0.0,
        "tpass_nu_tile_center": e_eff / e_alpha if e_alpha else 0.0,
        "tpass_nonempty_tiles": nonempty_tiles,
        "tpass_terminated_tiles": terminated_tiles,
        "tpass_final_t_mean": final_t_sum / (grid_x * grid_y),
    }


def _load_structural_views_and_gaussians(repo_root: Path, args, torch):
    """Load cameras and Gaussians without constructing image-bearing Camera objects.

    The original camera loader hardcodes CUDA and stores GT images. This probe
    only needs camera matrices and image dimensions, so it builds lightweight
    view objects directly from dataset reader metadata.
    """
    import numpy as np

    from scene.dataset_readers import sceneLoadTypeCallbacks
    from scene.gaussian_model import GaussianModel
    from utils.graphics_utils import getProjectionMatrix, getWorld2View2
    from utils.system_utils import searchForMaxIteration

    source_path = repo_root / "data" / args.dataset
    model_path = repo_root / "model" / args.dataset

    if (source_path / "sparse").exists():
        scene_info = sceneLoadTypeCallbacks["Colmap"](
            str(source_path), "images", args.split == "test"
        )
    elif (source_path / "transforms_train.json").exists():
        scene_info = sceneLoadTypeCallbacks["Blender"](str(source_path), False, False)
    else:
        raise FileNotFoundError(f"Could not detect scene type under {source_path}")

    loaded_iter = args.iteration
    checkpoint = model_path / "point_cloud" / f"iteration_{loaded_iter}" / "point_cloud.ply"
    if not checkpoint.is_file():
        raise FileNotFoundError(
            f"No trained Gaussian checkpoint found at {checkpoint}"
        )

    device = torch.device("cuda" if args.device == "cuda" and torch.cuda.is_available() else "cpu")

    views = []
    camera_infos = (
        scene_info.test_cameras if args.split == "test" else scene_info.train_cameras
    )
    for uid, cam in enumerate(camera_infos):
        orig_w, orig_h = cam.image.size
        if args.target_width is not None and args.target_height is not None:
            width, height = int(args.target_width), int(args.target_height)
        elif args.target_width is not None:
            width = int(args.target_width)
            height = int(round(width * orig_h / orig_w))
        elif args.target_height is not None:
            height = int(args.target_height)
            width = int(round(height * orig_w / orig_h))
        else:
            width, height = int(orig_w), int(orig_h)

        world_view = torch.tensor(
            getWorld2View2(cam.R, cam.T, np.array([0.0, 0.0, 0.0]), 1.0),
            dtype=torch.float32,
            device=device,
        ).transpose(0, 1)
        projection = getProjectionMatrix(
            znear=0.01,
            zfar=100.0,
            fovX=cam.FovX,
            fovY=cam.FovY,
        ).transpose(0, 1).to(device)
        full_proj = (world_view.unsqueeze(0).bmm(projection.unsqueeze(0))).squeeze(0)
        camera_center = world_view.inverse()[3, :3]
        views.append(
            SimpleNamespace(
                uid=uid,
                image_width=width,
                image_height=height,
                FoVx=cam.FovX,
                FoVy=cam.FovY,
                world_view_transform=world_view,
                projection_matrix=projection,
                full_proj_transform=full_proj,
                camera_center=camera_center,
            )
        )

    gaussians = GaussianModel(args.sh_degree)
    gaussians.load_ply(
        str(checkpoint)
    )
    return views, gaussians, loaded_iter


def analyze_view(view, gaussians, args, torch):
    from utils.general_utils import build_covariance_3d, build_covariance_2d
    from utils.graphics_utils import projection_ndc
    from utils.bb_utils import get_radius, get_AABB

    image_height, image_width = int(view.image_height), int(view.image_width)
    grid_x = (image_width + args.tile_size - 1) // args.tile_size
    grid_y = (image_height + args.tile_size - 1) // args.tile_size

    means3d_all = gaussians.get_xyz
    n_total = int(means3d_all.shape[0])

    mean_ndc, mean_view, in_mask = projection_ndc(
        means3d_all,
        view.world_view_transform,
        view.full_proj_transform,
    )
    n_frustum = int(in_mask.sum().item())
    if n_frustum == 0:
        return {
            "view_id": view.uid if hasattr(view, "uid") else -1,
            "width": image_width,
            "height": image_height,
            "n_total": n_total,
            "n_frustum": 0,
            "n_screen_valid": 0,
        }

    means3d = means3d_all[in_mask]
    mean_ndc = mean_ndc[in_mask]
    depths = mean_view[in_mask, 2]
    opacity = gaussians.get_opacity[in_mask].reshape(-1)
    scales = gaussians.get_scaling
    quaternions = gaussians.get_rotation

    cov3d = build_covariance_3d(scales, quaternions)[in_mask]
    cov2d = build_covariance_2d(
        mean3d=means3d,
        cov3d=cov3d,
        viewmatrix=view.world_view_transform,
        fov_x=view.FoVx,
        fov_y=view.FoVy,
        image_width=image_width,
        image_height=image_height,
    )

    det = cov2d[:, 0, 0] * cov2d[:, 1, 1] - cov2d[:, 0, 1] * cov2d[:, 0, 1]
    long_radius, _short_radius, r_mask = get_radius(cov2d, det)

    mean_coord_x = ((mean_ndc[..., 0] + 1) * image_width - 1.0) * 0.5
    mean_coord_y = ((mean_ndc[..., 1] + 1) * image_height - 1.0) * 0.5
    means2d = torch.stack([mean_coord_x, mean_coord_y], dim=-1)

    means2d = means2d[r_mask]
    cov2d = cov2d[r_mask]
    det = det[r_mask]
    opacity = opacity[r_mask]
    depths = depths[r_mask]
    long_radius = long_radius[r_mask]

    rect_min, rect_max, b_mask = get_AABB(
        means2d,
        long_radius,
        grid_x,
        grid_y,
        args.tile_size,
        args.tile_size,
    )
    if b_mask.numel() == 0 or int(b_mask.sum().item()) == 0:
        return {
            "view_id": view.uid if hasattr(view, "uid") else -1,
            "width": image_width,
            "height": image_height,
            "n_total": n_total,
            "n_frustum": n_frustum,
            "n_screen_valid": 0,
        }

    rect_min = rect_min[b_mask]
    rect_max = rect_max[b_mask]
    means2d = means2d[b_mask]
    cov2d = cov2d[b_mask]
    det = det[b_mask]
    opacity = opacity[b_mask]
    depths = depths[b_mask]

    det_inv = 1.0 / det
    conic = torch.stack(
        [
            cov2d[..., 1, 1] * det_inv,
            -cov2d[..., 1, 0] * det_inv,
            cov2d[..., 0, 0] * det_inv,
        ],
        dim=-1,
    )

    coverage = (
        (rect_max[:, 0] - rect_min[:, 0]).clamp(min=0)
        * (rect_max[:, 1] - rect_min[:, 1]).clamp(min=0)
    ).to(torch.float64)
    coverage_list = [float(x) for x in coverage.detach().cpu().tolist()]
    n_screen_valid = len(coverage_list)
    e_geom_tiles = float(sum(coverage_list))

    # AABB candidate pixel area under tile coverage. This is an upper-bound
    # approximation because boundary tiles are counted as full tiles.
    aabb_pixel_area = e_geom_tiles * float(args.tile_size * args.tile_size)

    # Continuous alpha-valid ellipse area:
    # q(p) <= h, h = 2 ln(opacity / tau_alpha). Area = pi * h * sqrt(det(cov2d)).
    # If opacity <= tau_alpha, the valid region is empty.
    h = 2.0 * torch.log(torch.clamp(opacity / args.tau_alpha, min=1e-30))
    h = torch.where((opacity > args.tau_alpha) & torch.isfinite(h), h, torch.zeros_like(h))
    alpha_area = math.pi * _finite_sum(h * torch.sqrt(det.clamp(min=0.0)))
    mu_area = alpha_area / aabb_pixel_area if aabb_pixel_area > 0 else 0.0

    hist = _hist_buckets(coverage_list)
    row = {
        "view_id": view.uid if hasattr(view, "uid") else -1,
        "width": image_width,
        "height": image_height,
        "tile_size": args.tile_size,
        "tau_alpha": args.tau_alpha,
        "n_total": n_total,
        "n_frustum": n_frustum,
        "n_screen_valid": n_screen_valid,
        "e_geom_tiles": e_geom_tiles,
        "lambda_tile": e_geom_tiles / n_screen_valid if n_screen_valid else 0.0,
        "aabb_pixel_area_upper": aabb_pixel_area,
        "alpha_area_continuous": alpha_area,
        "mu_alpha_area": mu_area,
        "k_mean": e_geom_tiles / n_screen_valid if n_screen_valid else 0.0,
        "k_p50": _quantile(coverage_list, 0.50),
        "k_p90": _quantile(coverage_list, 0.90),
        "k_p99": _quantile(coverage_list, 0.99),
        "k_max": max(coverage_list) if coverage_list else 0.0,
    }
    row.update(hist)
    if args.transmittance_pass:
        row.update(
            _tile_center_transmittance_pass(
                rect_min=rect_min,
                rect_max=rect_max,
                means2d=means2d,
                conic=conic,
                opacity=opacity,
                depths=depths,
                grid_x=grid_x,
                grid_y=grid_y,
                tile_size=args.tile_size,
                tau_alpha=args.tau_alpha,
                tau_t=args.tau_t,
                max_edges=args.transmittance_max_edges,
                torch=torch,
            )
        )
    return row


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Collect structural redundancy statistics without final rendering."
    )
    parser.add_argument("--repo_root", default="/data/peiminnan/3DGS-Arch")
    parser.add_argument("--dataset", default="train")
    parser.add_argument("--iteration", type=int, choices=(7000, 30000), required=True)
    parser.add_argument("--split", choices=("train", "test"), required=True)
    parser.add_argument("--target_width", type=int, default=1920)
    parser.add_argument("--target_height", type=int, default=1080)
    parser.add_argument("--tile_size", type=int, default=16)
    parser.add_argument("--tau_alpha", type=float, default=1.0 / 255.0)
    parser.add_argument("--tau_t", type=float, default=1e-4)
    parser.add_argument("--sh_degree", type=int, default=3)
    parser.add_argument("--num_views", type=int, default=10)
    parser.add_argument("--start_view", type=int, default=0)
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument(
        "--transmittance_pass",
        action="store_true",
        help="Run a tile-center alpha/T pass to approximate E_alpha -> E_eff.",
    )
    parser.add_argument(
        "--transmittance_max_edges",
        type=int,
        default=20_000_000,
        help="Skip the optional T pass if AABB Gaussian-tile edges exceed this value.",
    )
    parser.add_argument(
        "--out_dir",
        default="/data/peiminnan/3DGS-Arch/tcad_extension/08_structural_redundancy_model/results",
    )
    args = parser.parse_args()

    repo_root = Path(args.repo_root).resolve()
    _insert_repo_paths(repo_root)

    import torch
    if args.device == "cuda" and torch.cuda.is_available():
        torch.set_default_device("cuda")
    else:
        args.device = "cpu"
        torch.set_default_device("cpu")
    torch.set_grad_enabled(False)
    views, gaussians, loaded_iter = _load_structural_views_and_gaussians(
        repo_root, args, torch
    )

    selected = views[args.start_view : args.start_view + args.num_views]
    rows = [analyze_view(view, gaussians, args, torch) for view in selected]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pass_tag = "_tpass" if args.transmittance_pass else ""
    tag = (
        f"{args.dataset}_{args.split}_{args.iteration}_{args.target_width}x{args.target_height}"
        f"_tile{args.tile_size}_a{args.tau_alpha:g}{pass_tag}"
    )
    csv_path = out_dir / f"{tag}_structural_stats.csv"
    json_path = out_dir / f"{tag}_run_config.json"

    fieldnames = sorted({key for row in rows for key in row.keys()})
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    config = vars(args).copy()
    config["loaded_iter"] = loaded_iter
    config["output_csv"] = str(csv_path)
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    print(f"Wrote {csv_path}")
    print(f"Wrote {json_path}")


if __name__ == "__main__":
    main()
