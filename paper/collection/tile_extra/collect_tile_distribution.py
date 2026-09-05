#!/usr/bin/env python3
"""Collect exact per-tile list distributions from the validated E0 renderer."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-runner", type=Path, required=True)
    parser.add_argument("--code-root", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--build-lib", type=Path, required=True)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--iteration", type=int, required=True)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--height", type=int, required=True)
    parser.add_argument("--tile-size", type=int, required=True)
    parser.add_argument("--start-view", type=int, default=0)
    parser.add_argument("--views", type=int, default=16)
    parser.add_argument("--out-dir", type=Path, required=True)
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


def load_base_runner(path: Path):
    spec = importlib.util.spec_from_file_location("validated_e0_runner", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load base runner: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def gini(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0 or np.all(values == 0):
        return 0.0
    if np.any(values < 0):
        raise ValueError("Gini input must be nonnegative")
    ordered = np.sort(values)
    indices = np.arange(1, ordered.size + 1, dtype=np.float64)
    return float(
        (2.0 * np.sum(indices * ordered) / (ordered.size * ordered.sum()))
        - (ordered.size + 1.0) / ordered.size
    )


def top_fraction_share(values: np.ndarray, fraction: float) -> float:
    values = np.asarray(values, dtype=np.float64)
    total = float(values.sum())
    if values.size == 0 or total == 0.0:
        return 0.0
    count = max(1, int(np.ceil(values.size * fraction)))
    return float(np.partition(values, values.size - count)[-count:].sum() / total)


def distribution_stats(values: np.ndarray) -> dict[str, float | int]:
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return {
            "task_count": 0,
            "mean": 0.0,
            "std": 0.0,
            "cv": 0.0,
            "p50": 0.0,
            "p95": 0.0,
            "p99": 0.0,
            "max": 0.0,
            "max_over_mean": 0.0,
            "p95_over_mean": 0.0,
            "gini": 0.0,
            "top1pct_work_share": 0.0,
        }
    mean = float(values.mean())
    p95 = float(np.quantile(values, 0.95))
    return {
        "task_count": int(values.size),
        "mean": mean,
        "std": float(values.std(ddof=0)),
        "cv": float(values.std(ddof=0) / mean) if mean else 0.0,
        "p50": float(np.quantile(values, 0.50)),
        "p95": p95,
        "p99": float(np.quantile(values, 0.99)),
        "max": int(values.max()),
        "max_over_mean": float(values.max() / mean) if mean else 0.0,
        "p95_over_mean": float(p95 / mean) if mean else 0.0,
        "gini": gini(values),
        "top1pct_work_share": top_fraction_share(values, 0.01),
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise RuntimeError("No rows to write")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    base = load_base_runner(args.base_runner)
    actual_tile = base.compiled_tile_size(args.source_root)
    if actual_tile != args.tile_size:
        raise ValueError(f"Requested tile {args.tile_size}, build is {actual_tile}")

    args.out_dir.mkdir(parents=True, exist_ok=False)
    raw_dir = args.out_dir / "raw_tile_lists"
    raw_dir.mkdir()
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
    extension_path = Path(raster_module._C.__file__)

    metadata = {
        "experiment": "runtime_tile_distribution_r1",
        "run_id": args.run_id,
        "scene": args.scene,
        "split": "test",
        "test_view_count": test_view_count,
        "selected_test_indices": [view.split_index for view in views],
        "iteration": args.iteration,
        "width": args.width,
        "height": args.height,
        "tile_size": args.tile_size,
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
        "base_runner": str(args.base_runner),
        "base_runner_sha256": sha256_file(args.base_runner),
        "instrumented_source_root": str(args.source_root),
        "instrumented_source_sha256": base.source_hashes(args.source_root),
        "extension": str(extension_path),
        "extension_sha256": sha256_file(extension_path),
        "model_path": str(model_path),
        "model_bytes": model_path.stat().st_size,
        "model_sha256": sha256_file(model_path),
        "n_resident": int(gaussians.get_xyz.shape[0]),
        "task_scope": {
            "all_tiles": "all launch-grid tiles, including zero-length lists",
            "nonempty_tiles": "tiles with Gaussian-list length greater than zero",
        },
        "argv": sys.argv,
    }

    rows: list[dict] = []
    raw_manifest: list[dict] = []
    with torch.no_grad():
        for view in views:
            inputs = base.make_inputs(
                view, gaussians, torch, raster_module, debug=args.debug
            )
            rasterizer = raster_module.GaussianRasterizer(
                raster_settings=inputs["raster_settings"]
            )
            means2d = torch.zeros_like(inputs["means3D"])
            normal_color, normal_radii = rasterizer(
                means3D=inputs["means3D"],
                means2D=means2d,
                shs=inputs["sh"],
                colors_precomp=None,
                opacities=inputs["opacities"],
                scales=inputs["scales"],
                rotations=inputs["rotations"],
                cov3D_precomp=None,
            )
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
                    f"Instrumented output mismatch for view {view.split_index}: "
                    f"max_abs={max_abs_diff}, radii_equal={radii_equal}"
                )
            if count_stage_times.numel() != 0:
                raise RuntimeError("Count mode unexpectedly returned timing data")

            tile_array = tile_lengths.flatten().to("cpu", torch.int64).numpy()
            pixel_counts = (
                pixel_work.reshape(pixel_work.shape[0], -1)
                .sum(dim=1, dtype=torch.int64)
                .cpu()
                .numpy()
            )
            if int(n_pair) != int(tile_array.sum()):
                raise RuntimeError("N_pair does not match tile-list sum")
            if not int(pixel_counts[0]) >= int(pixel_counts[1]) >= int(pixel_counts[2]):
                raise RuntimeError("candidate/eval/blend hierarchy failed")

            raw_path = raw_dir / f"view_{view.split_index:03d}.npz"
            np.savez_compressed(
                raw_path,
                tile_list_length=tile_array,
                grid_shape=np.asarray(tile_lengths.shape, dtype=np.int64),
            )
            raw_manifest.append(
                {
                    "view_id": view.split_index,
                    "camera_uid": view.uid,
                    "file": str(raw_path.relative_to(args.out_dir)),
                    "sha256": sha256_file(raw_path),
                    "tile_count": int(tile_array.size),
                    "n_pair": int(tile_array.sum()),
                }
            )

            common = {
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
                "n_resident": int(inputs["means3D"].shape[0]),
                "n_nearpass": int(visibility_flags[0].sum(dtype=torch.int64).item()),
                "n_active": int(visibility_flags[1].sum(dtype=torch.int64).item()),
                "n_pair": int(n_pair),
                "n_candidate": int(pixel_counts[0]),
                "n_eval": int(pixel_counts[1]),
                "n_blend": int(pixel_counts[2]),
                "output_max_abs_diff": max_abs_diff,
                "radii_equal": radii_equal,
                "raw_file": str(raw_path.relative_to(args.out_dir)),
            }
            scopes = {
                "all_tiles": tile_array,
                "nonempty_tiles": tile_array[tile_array > 0],
            }
            for scope, values in scopes.items():
                rows.append({**common, "task_scope": scope, **distribution_stats(values)})

    write_csv(args.out_dir / "tile_distribution.csv", rows)
    (args.out_dir / "raw_manifest.json").write_text(
        json.dumps(raw_manifest, indent=2), encoding="utf-8"
    )
    (args.out_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
