#!/usr/bin/env python3
"""Matched forward benchmark for Local-GS and its same-source baseline."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-runner", type=Path, required=True)
    parser.add_argument("--code-root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--build-lib", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--variant", choices=("baseline", "localgs"), required=True)
    parser.add_argument("--bracket", choices=("pre", "optimized", "post"), required=True)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--iteration", type=int, default=30000)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--height", type=int, required=True)
    parser.add_argument("--start-view", type=int, default=0)
    parser.add_argument("--views", type=int, default=16)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--save-raw-views", type=int, default=2)
    parser.add_argument("--ssim-source", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise RuntimeError("No rows to write")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def p95(values: list[float]) -> float:
    return float(np.quantile(np.asarray(values, dtype=np.float64), 0.95))


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=False)
    raw_dir = args.out_dir / "raw_outputs"
    raw_dir.mkdir()

    base = load_module(args.base_runner, "validated_e0_runner_localgs")
    ssim_module = load_module(args.ssim_source, "validated_ssim_localgs")
    sys.path.insert(0, str(args.code_root))
    sys.path.insert(0, str(args.build_lib))
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

    import torch
    import diff_gaussian_rasterization as raster_module
    from scene.gaussian_model import GaussianModel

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
    views, test_view_count = base.build_views(args, torch)
    gaussians = GaussianModel(3)
    gaussians.load_ply(str(model_path))
    scores = torch.zeros_like(gaussians.get_opacity)

    extension_path = Path(raster_module._C.__file__)
    forward_source = args.source_root / "cuda_rasterizer" / "forward.cu"
    metadata = {
        "experiment": "localgs_forward_matched_r1",
        "run_id": args.run_id,
        "variant": args.variant,
        "bracket": args.bracket,
        "scene": args.scene,
        "split": "test",
        "test_view_count": test_view_count,
        "selected_test_indices": [view.split_index for view in views],
        "iteration": args.iteration,
        "width": args.width,
        "height": args.height,
        "warmup": args.warmup,
        "repeats": args.repeats,
        "gpu": torch.cuda.get_device_name(0),
        "driver": subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader", "-i", "0"],
            text=True,
        ).strip(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "source_commit": args.source_commit,
        "source_root": str(args.source_root),
        "forward_source_sha256": sha256_file(forward_source),
        "extension": str(extension_path),
        "extension_sha256": sha256_file(extension_path),
        "model_path": str(model_path),
        "model_sha256": sha256_file(model_path),
        "n_resident": int(gaussians.get_xyz.shape[0]),
        "timing_semantics": {
            "kernel_ms": "repository-internal CUDA event around complete forward rasterizer path",
            "external_gpu_ms": "external CUDA events around the Python rasterizer call",
            "wall_ms": "synchronized host wall time around the same call",
        },
        "known_source_behavior": {
            "radii": "official Local-GS source leaves the forward radii write disabled; n_active is therefore unavailable in this experiment"
        },
        "argv": sys.argv,
    }

    raw_rows: list[dict] = []
    summary_rows: list[dict] = []
    with torch.no_grad():
        for local_view_index, view in enumerate(views):
            inputs = base.make_inputs(view, gaussians, torch, raster_module)
            rasterizer = raster_module.GaussianRasterizer(
                raster_settings=inputs["raster_settings"]
            )
            means2d = torch.zeros_like(inputs["means3D"])

            def render_once():
                return rasterizer(
                    means3D=inputs["means3D"],
                    means2D=means2d,
                    shs=inputs["sh"],
                    colors_precomp=None,
                    opacities=inputs["opacities"],
                    scores=scores,
                    scales=inputs["scales"],
                    rotations=inputs["rotations"],
                    cov3D_precomp=None,
                )

            torch.cuda.reset_peak_memory_stats()
            rendered, radii, kernel_times = render_once()
            torch.cuda.synchronize()
            peak_allocated = int(torch.cuda.max_memory_allocated())
            peak_reserved = int(torch.cuda.max_memory_reserved())

            gt = base.gt_tensor(view.gt_image, args.width, args.height, torch)
            image = rendered.clamp(0.0, 1.0)
            mse = float(torch.mean((image - gt) ** 2).item())
            psnr = float(-10.0 * math.log10(max(mse, 1.0e-12)))
            ssim = float(ssim_module.ssim(image.unsqueeze(0), gt.unsqueeze(0)).item())
            image_sha256 = hashlib.sha256(
                image.detach().cpu().numpy().tobytes(order="C")
            ).hexdigest()
            radii_sha256 = hashlib.sha256(
                radii.detach().cpu().numpy().tobytes(order="C")
            ).hexdigest()
            if local_view_index < args.save_raw_views and args.bracket != "post":
                raw_path = raw_dir / f"view_{view.split_index:03d}.npz"
                np.savez_compressed(
                    raw_path,
                    image=image.detach().cpu().numpy(),
                    radii=radii.detach().cpu().numpy(),
                )

            for _ in range(args.warmup):
                render_once()
            torch.cuda.synchronize()

            view_rows = []
            for repeat in range(args.repeats):
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                torch.cuda.synchronize()
                wall_start = time.perf_counter()
                start.record()
                _, _, kernel_times = render_once()
                end.record()
                torch.cuda.synchronize()
                row = {
                    "run_id": args.run_id,
                    "variant": args.variant,
                    "bracket": args.bracket,
                    "scene": args.scene,
                    "view_id": view.split_index,
                    "camera_uid": view.uid,
                    "repeat": repeat,
                    "kernel_ms": float(kernel_times[0].item()),
                    "external_gpu_ms": float(start.elapsed_time(end)),
                    "wall_ms": float((time.perf_counter() - wall_start) * 1000.0),
                }
                raw_rows.append(row)
                view_rows.append(row)

            summary_rows.append(
                {
                    "run_id": args.run_id,
                    "variant": args.variant,
                    "bracket": args.bracket,
                    "scene": args.scene,
                    "view_id": view.split_index,
                    "camera_uid": view.uid,
                    "image_name": view.image_name,
                    "iteration": args.iteration,
                    "width": args.width,
                    "height": args.height,
                    "n_resident": int(inputs["means3D"].shape[0]),
                    "n_active": "",
                    "kernel_ms_median": statistics.median(row["kernel_ms"] for row in view_rows),
                    "kernel_ms_p95": p95([row["kernel_ms"] for row in view_rows]),
                    "external_gpu_ms_median": statistics.median(row["external_gpu_ms"] for row in view_rows),
                    "external_gpu_ms_p95": p95([row["external_gpu_ms"] for row in view_rows]),
                    "wall_ms_median": statistics.median(row["wall_ms"] for row in view_rows),
                    "wall_ms_p95": p95([row["wall_ms"] for row in view_rows]),
                    "peak_vram_allocated_bytes": peak_allocated,
                    "peak_vram_reserved_bytes": peak_reserved,
                    "psnr": psnr,
                    "ssim": ssim,
                    "image_sha256": image_sha256,
                    "radii_sha256": radii_sha256,
                }
            )

    write_csv(args.out_dir / "timing_raw.csv", raw_rows)
    write_csv(args.out_dir / "view_summary.csv", summary_rows)
    (args.out_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
