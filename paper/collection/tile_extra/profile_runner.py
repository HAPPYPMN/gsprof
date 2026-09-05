#!/usr/bin/env python3
"""Exact E0 validation for the instrumented reference 3DGS rasterizer."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image


STAGE_NAMES = (
    "preprocess_ms",
    "pair_scan_ms",
    "pair_materialize_ms",
    "sort_ms",
    "range_ms",
    "raster_ms",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--code-root", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--build-lib", type=Path, required=True)
    parser.add_argument("--ssim-source", type=Path, required=True)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--iteration", type=int, choices=(7000, 30000), required=True)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--height", type=int, required=True)
    parser.add_argument("--tile-size", type=int, default=16)
    parser.add_argument("--start-view", type=int, default=0)
    parser.add_argument("--views", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--save-images", type=int, default=2)
    parser.add_argument("--debug", action="store_true")
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git_head(path: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"


def load_ssim(path: Path):
    spec = importlib.util.spec_from_file_location("e0_quality_loss_utils", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load SSIM source: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.ssim


def p95(values: list[float]) -> float:
    return float(np.quantile(np.asarray(values, dtype=np.float64), 0.95))


def source_hashes(source_root: Path) -> dict[str, str]:
    relative_paths = (
        "cuda_rasterizer/config.h",
        "cuda_rasterizer/forward.cu",
        "cuda_rasterizer/forward.h",
        "cuda_rasterizer/rasterizer.h",
        "cuda_rasterizer/rasterizer_impl.cu",
        "rasterize_points.cu",
        "rasterize_points.h",
        "ext.cpp",
        "diff_gaussian_rasterization/__init__.py",
    )
    return {
        relative: sha256_file(source_root / relative)
        for relative in relative_paths
    }


def compiled_tile_size(source_root: Path) -> int:
    text = (source_root / "cuda_rasterizer" / "config.h").read_text(
        encoding="utf-8"
    )
    block_x = re.search(r"#define\s+BLOCK_X\s+(\d+)", text)
    block_y = re.search(r"#define\s+BLOCK_Y\s+(\d+)", text)
    if block_x is None or block_y is None:
        raise RuntimeError("Cannot parse BLOCK_X/BLOCK_Y from config.h")
    x, y = int(block_x.group(1)), int(block_y.group(1))
    if x != y:
        raise RuntimeError(f"Only square tiles are supported, got {x}x{y}")
    return x


def build_views(args: argparse.Namespace, torch):
    from scene.dataset_readers import sceneLoadTypeCallbacks
    from utils.graphics_utils import getProjectionMatrix, getWorld2View2

    source_path = args.data_root / args.scene
    if (source_path / "sparse").exists():
        scene_info = sceneLoadTypeCallbacks["Colmap"](
            str(source_path), "images", True
        )
    elif (source_path / "transforms_train.json").exists():
        scene_info = sceneLoadTypeCallbacks["Blender"](
            str(source_path), False, True
        )
    else:
        raise FileNotFoundError(f"Unsupported scene layout: {source_path}")

    if not scene_info.test_cameras:
        raise RuntimeError("Official eval split yielded no test cameras")

    selected = scene_info.test_cameras[
        args.start_view : args.start_view + args.views
    ]
    if len(selected) != args.views:
        raise RuntimeError(
            f"Requested {args.views} test views, received {len(selected)}"
        )

    views = []
    for split_index, camera in enumerate(selected, start=args.start_view):
        world_view = torch.tensor(
            getWorld2View2(
                camera.R,
                camera.T,
                np.asarray([0.0, 0.0, 0.0]),
                1.0,
            ),
            dtype=torch.float32,
            device="cuda",
        ).transpose(0, 1)
        projection = getProjectionMatrix(
            znear=0.01,
            zfar=100.0,
            fovX=camera.FovX,
            fovY=camera.FovY,
        ).transpose(0, 1).cuda()
        full_projection = (
            world_view.unsqueeze(0).bmm(projection.unsqueeze(0))
        ).squeeze(0)
        camera_center = world_view.inverse()[3, :3]
        views.append(
            SimpleNamespace(
                split_index=split_index,
                uid=int(camera.uid),
                image_name=str(camera.image_name),
                image_width=args.width,
                image_height=args.height,
                FoVx=float(camera.FovX),
                FoVy=float(camera.FovY),
                world_view_transform=world_view,
                full_proj_transform=full_projection,
                camera_center=camera_center,
                gt_image=camera.image,
            )
        )
    return views, len(scene_info.test_cameras)


def make_inputs(view, gaussians, torch, raster_module, debug=False):
    settings = raster_module.GaussianRasterizationSettings(
        image_height=view.image_height,
        image_width=view.image_width,
        tanfovx=math.tan(view.FoVx * 0.5),
        tanfovy=math.tan(view.FoVy * 0.5),
        bg=torch.zeros(3, dtype=torch.float32, device="cuda"),
        scale_modifier=1.0,
        viewmatrix=view.world_view_transform,
        projmatrix=view.full_proj_transform,
        sh_degree=gaussians.active_sh_degree,
        campos=view.camera_center,
        prefiltered=False,
        debug=debug,
    )
    return {
        "means3D": gaussians.get_xyz,
        "sh": gaussians.get_features,
        "colors_precomp": torch.Tensor([]),
        "opacities": gaussians.get_opacity,
        "scales": gaussians.get_scaling,
        "rotations": gaussians.get_rotation,
        "cov3Ds_precomp": torch.Tensor([]),
        "raster_settings": settings,
    }


def gt_tensor(image: Image.Image, width: int, height: int, torch):
    resized = image.convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
    array = np.asarray(resized, dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).cuda()


def save_tensor_image(tensor, path: Path):
    array = (
        tensor.detach()
        .clamp(0.0, 1.0)
        .mul(255.0)
        .byte()
        .permute(1, 2, 0)
        .cpu()
        .numpy()
    )
    Image.fromarray(array, mode="RGB").save(path)


def main() -> None:
    args = parse_args()
    actual_tile_size = compiled_tile_size(args.source_root)
    if args.tile_size != actual_tile_size:
        raise ValueError(
            f"Requested tile {args.tile_size}, build is {actual_tile_size}"
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "images").mkdir(exist_ok=True)

    sys.path.insert(0, str(args.code_root))
    sys.path.insert(0, str(args.build_lib))
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

    import torch
    import diff_gaussian_rasterization as raster_module
    from scene.gaussian_model import GaussianModel

    ssim = load_ssim(args.ssim_source)

    torch.cuda.set_device(0)
    torch.set_default_device("cuda")
    torch.manual_seed(0)
    np.random.seed(0)

    model_path = (
        args.model_root
        / args.scene
        / "point_cloud"
        / f"iteration_{args.iteration}"
        / "point_cloud.ply"
    )
    if not model_path.is_file():
        raise FileNotFoundError(model_path)

    views, test_view_count = build_views(args, torch)
    gaussians = GaussianModel(3)
    gaussians.load_ply(str(model_path))
    gaussian_tensors = {
        "xyz": gaussians.get_xyz,
        "features": gaussians.get_features,
        "opacity": gaussians.get_opacity,
        "scaling": gaussians.get_scaling,
        "rotation": gaussians.get_rotation,
    }
    non_cuda = [name for name, tensor in gaussian_tensors.items() if not tensor.is_cuda]
    if non_cuda:
        raise RuntimeError(f"Gaussian tensors are not on CUDA: {non_cuda}")

    extension_path = Path(raster_module._C.__file__)
    metadata = {
        "run_id": args.run_id,
        "scene": args.scene,
        "split": "test",
        "test_view_count": test_view_count,
        "selected_test_indices": [view.split_index for view in views],
        "iteration": args.iteration,
        "width": args.width,
        "height": args.height,
        "tile_size": args.tile_size,
        "warmup": args.warmup,
        "repeats": args.repeats,
        "gpu": torch.cuda.get_device_name(0),
        "driver": subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=driver_version",
                "--format=csv,noheader",
                "-i",
                "0",
            ],
            text=True,
        ).strip(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "code_root": str(args.code_root),
        "code_commit": git_head(args.code_root),
        "build_lib": str(args.build_lib),
        "instrumented_source_root": str(args.source_root),
        "instrumented_source_sha256": source_hashes(args.source_root),
        "extension": str(extension_path),
        "extension_sha256": sha256_file(extension_path),
        "model_path": str(model_path),
        "model_bytes": model_path.stat().st_size,
        "model_sha256": sha256_file(model_path),
        "ssim_source": str(args.ssim_source),
        "ssim_source_sha256": sha256_file(args.ssim_source),
        "n_resident": int(gaussians.get_xyz.shape[0]),
        "tensor_device": str(gaussians.get_xyz.device),
        "argv": sys.argv,
        "counter_semantics": {
            "n_nearpass": "preprocess in_frustum; reference code tests only p_view.z > 0.2",
            "n_active": "preprocess reaches nonempty screen-tile rectangle",
            "n_pair": "point_offsets[P-1] / num_rendered",
            "n_candidate": "renderCUDA contributor increment",
            "n_eval": "power <= 0 immediately before exp(power)",
            "n_blend": "after alpha and transmittance tests, before RGB update",
        },
    }

    summary_rows = []
    timing_rows = []
    quality_pairs = []
    with torch.no_grad():
        for local_view_index, view in enumerate(views):
            inputs = make_inputs(
                view, gaussians, torch, raster_module, debug=args.debug
            )
            normal_rasterizer = raster_module.GaussianRasterizer(
                raster_settings=inputs["raster_settings"]
            )
            means2d = torch.zeros_like(inputs["means3D"])
            torch.cuda.reset_peak_memory_stats()
            normal_color, normal_radii = normal_rasterizer(
                means3D=inputs["means3D"],
                means2D=means2d,
                shs=inputs["sh"],
                colors_precomp=None,
                opacities=inputs["opacities"],
                scales=inputs["scales"],
                rotations=inputs["rotations"],
                cov3D_precomp=None,
            )
            torch.cuda.synchronize()
            peak_vram_allocated_bytes = torch.cuda.max_memory_allocated()
            peak_vram_reserved_bytes = torch.cuda.max_memory_reserved()

            (
                n_pair,
                count_color,
                count_radii,
                visibility_flags,
                pixel_work,
                tile_lengths,
                count_stage_times,
            ) = raster_module.rasterize_gaussians_instrumented(
                **inputs,
                collect_counts=True,
                collect_timing=False,
            )
            torch.cuda.synchronize()

            max_abs_diff = float((normal_color - count_color).abs().max().item())
            radii_equal = bool(torch.equal(normal_radii, count_radii))
            if max_abs_diff != 0.0 or not radii_equal:
                raise RuntimeError(
                    f"Instrumented output mismatch: max_abs={max_abs_diff}, "
                    f"radii_equal={radii_equal}"
                )
            if count_stage_times.numel() != 0:
                raise RuntimeError("Count mode unexpectedly returned timing data")

            n_resident = int(inputs["means3D"].shape[0])
            n_nearpass = int(visibility_flags[0].sum(dtype=torch.int64).item())
            n_active = int(visibility_flags[1].sum(dtype=torch.int64).item())
            n_active_from_radii = int((count_radii > 0).sum().item())
            n_candidate = int(pixel_work[0].sum(dtype=torch.int64).item())
            n_eval = int(pixel_work[1].sum(dtype=torch.int64).item())
            n_blend = int(pixel_work[2].sum(dtype=torch.int64).item())
            tile_pair_sum = int(tile_lengths.sum(dtype=torch.int64).item())

            if not n_resident >= n_nearpass >= n_active:
                raise RuntimeError("resident/nearpass/active hierarchy failed")
            if n_active != n_active_from_radii:
                raise RuntimeError("active flags do not match radii > 0")
            if int(n_pair) != tile_pair_sum:
                raise RuntimeError("N_pair does not match sum of tile-list lengths")
            if not n_candidate >= n_eval >= n_blend >= 0:
                raise RuntimeError("candidate/eval/blend hierarchy failed")

            for _ in range(args.warmup):
                normal_rasterizer(
                    means3D=inputs["means3D"],
                    means2D=means2d,
                    shs=inputs["sh"],
                    colors_precomp=None,
                    opacities=inputs["opacities"],
                    scales=inputs["scales"],
                    rotations=inputs["rotations"],
                    cov3D_precomp=None,
                )
            torch.cuda.synchronize()

            view_timings = []
            for repeat in range(args.repeats):
                timing_result = raster_module.rasterize_gaussians_instrumented(
                    **inputs,
                    collect_counts=False,
                    collect_timing=True,
                )
                stage_values = [float(value) for value in timing_result[-1].tolist()]
                del timing_result
                if len(stage_values) != len(STAGE_NAMES):
                    raise RuntimeError("Unexpected stage timing vector")
                if any((not math.isfinite(value)) or value <= 0 for value in stage_values):
                    raise RuntimeError(f"Invalid stage time: {stage_values}")

                gpu_start = torch.cuda.Event(enable_timing=True)
                gpu_end = torch.cuda.Event(enable_timing=True)
                torch.cuda.synchronize()
                wall_start = time.perf_counter()
                gpu_start.record()
                normal_rasterizer(
                    means3D=inputs["means3D"],
                    means2D=means2d,
                    shs=inputs["sh"],
                    colors_precomp=None,
                    opacities=inputs["opacities"],
                    scales=inputs["scales"],
                    rotations=inputs["rotations"],
                    cov3D_precomp=None,
                )
                gpu_end.record()
                torch.cuda.synchronize()
                wall_ms = (time.perf_counter() - wall_start) * 1000.0
                e2e_gpu_ms = float(gpu_start.elapsed_time(gpu_end))
                timing_row = {
                    "run_id": args.run_id,
                    "scene": args.scene,
                    "split": "test",
                    "view_id": view.split_index,
                    "camera_uid": view.uid,
                    "iteration": args.iteration,
                    "width": args.width,
                    "height": args.height,
                    "tile_x": args.tile_size,
                    "tile_y": args.tile_size,
                    "repeat": repeat,
                    **dict(zip(STAGE_NAMES, stage_values)),
                    "stage_sum_ms": sum(stage_values),
                    "e2e_gpu_ms": e2e_gpu_ms,
                    "e2e_wall_ms": wall_ms,
                }
                view_timings.append(timing_row)
                timing_rows.append(timing_row)

            gt = gt_tensor(view.gt_image, args.width, args.height, torch)
            render = count_color.clamp(0.0, 1.0)
            mse = float(torch.mean((render - gt) ** 2).item())
            psnr_value = float(-10.0 * math.log10(max(mse, 1.0e-12)))
            ssim_value = float(
                ssim(render.unsqueeze(0), gt.unsqueeze(0)).item()
            )
            quality_pairs.append((render.detach().cpu(), gt.detach().cpu()))

            tile_values = tile_lengths.flatten().to(torch.float32)
            stage_columns = {
                f"{name}_median": statistics.median(
                    [row[name] for row in view_timings]
                )
                for name in STAGE_NAMES
            }
            stage_columns.update(
                {
                    f"{name}_p95": p95([row[name] for row in view_timings])
                    for name in STAGE_NAMES
                }
            )
            summary_rows.append(
                {
                    "run_id": args.run_id,
                    "scene": args.scene,
                    "split": "test",
                    "view_id": view.split_index,
                    "camera_uid": view.uid,
                    "image_name": view.image_name,
                    "iteration": args.iteration,
                    "width": args.width,
                    "height": args.height,
                    "tile_x": args.tile_size,
                    "tile_y": args.tile_size,
                    "sh_degree": int(gaussians.active_sh_degree),
                    "n_resident": n_resident,
                    "n_frustum": "",
                    "n_nearpass": n_nearpass,
                    "n_active": n_active,
                    "n_pair": int(n_pair),
                    "n_candidate": n_candidate,
                    "n_eval": n_eval,
                    "n_blend": n_blend,
                    "n_pixel": args.width * args.height,
                    "k_blend": n_blend / (args.width * args.height),
                    "tile_count": int(tile_lengths.numel()),
                    "nonempty_tile_count": int((tile_lengths > 0).sum().item()),
                    "tile_list_p50": float(torch.quantile(tile_values, 0.50).item()),
                    "tile_list_p95": float(torch.quantile(tile_values, 0.95).item()),
                    "tile_list_max": int(tile_lengths.max().item()),
                    "e2e_gpu_ms_median": statistics.median(
                        [row["e2e_gpu_ms"] for row in view_timings]
                    ),
                    "e2e_gpu_ms_p95": p95(
                        [row["e2e_gpu_ms"] for row in view_timings]
                    ),
                    "e2e_wall_ms_median": statistics.median(
                        [row["e2e_wall_ms"] for row in view_timings]
                    ),
                    "e2e_wall_ms_p95": p95(
                        [row["e2e_wall_ms"] for row in view_timings]
                    ),
                    "model_file_bytes": model_path.stat().st_size,
                    "peak_vram_allocated_bytes": peak_vram_allocated_bytes,
                    "peak_vram_reserved_bytes": peak_vram_reserved_bytes,
                    "psnr": psnr_value,
                    "ssim": ssim_value,
                    "lpips": "",
                    "output_max_abs_diff": max_abs_diff,
                    "radii_equal": radii_equal,
                    "warmup_count": args.warmup,
                    "repeat_count": args.repeats,
                    **stage_columns,
                }
            )
            if local_view_index < args.save_images:
                save_tensor_image(
                    render,
                    args.out_dir / "images" / f"view_{view.split_index:03d}_render.png",
                )
                save_tensor_image(
                    gt,
                    args.out_dir / "images" / f"view_{view.split_index:03d}_gt.png",
                )

    import lpips

    lpips_model = lpips.LPIPS(net="alex").cuda().eval()
    with torch.no_grad():
        for row, (render_cpu, gt_cpu) in zip(summary_rows, quality_pairs):
            render_lpips = render_cpu.unsqueeze(0).cuda().mul(2.0).sub(1.0)
            gt_lpips = gt_cpu.unsqueeze(0).cuda().mul(2.0).sub(1.0)
            row["lpips"] = float(lpips_model(render_lpips, gt_lpips).item())
    lpips_root = Path(lpips.__file__).resolve().parent
    lpips_weight = lpips_root / "weights" / "v0.1" / "alex.pth"
    metadata["lpips"] = {
        "version": importlib.metadata.version("lpips"),
        "module": str(Path(lpips.__file__).resolve()),
        "linear_weight": str(lpips_weight),
        "linear_weight_sha256": sha256_file(lpips_weight),
    }

    summary_path = args.out_dir / "profile_summary.csv"
    timing_path = args.out_dir / "timing_raw.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)
    with timing_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(timing_rows[0]))
        writer.writeheader()
        writer.writerows(timing_rows)
    with (args.out_dir / "manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, ensure_ascii=False)

    print(f"PROFILE_PASS run_id={args.run_id} views={len(summary_rows)}")
    print(summary_path)
    print(timing_path)


if __name__ == "__main__":
    main()
