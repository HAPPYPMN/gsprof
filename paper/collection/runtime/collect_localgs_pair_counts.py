#!/usr/bin/env python3
"""Collect the Gaussian--tile pair count returned by Local-GS C++ forward."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import os
import platform
import subprocess
import sys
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
    parser.add_argument("--scene", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--iteration", type=int, default=30000)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--height", type=int, required=True)
    parser.add_argument("--start-view", type=int, default=0)
    parser.add_argument("--views", type=int, default=16)
    parser.add_argument("--out-dir", type=Path, required=True)
    return parser.parse_args()


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=False)
    base = load_module(args.base_runner, "validated_e0_runner_localgs_counts")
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
    views, test_view_count = base.build_views(args, torch)
    gaussians = GaussianModel(3)
    gaussians.load_ply(str(model_path))

    extension_path = Path(raster_module._C.__file__)
    rows = []
    with torch.no_grad():
        for view in views:
            inputs = base.make_inputs(view, gaussians, torch, raster_module)
            settings = inputs["raster_settings"]
            direct_args = (
                settings.bg,
                inputs["means3D"],
                inputs["colors_precomp"],
                inputs["opacities"],
                inputs["scales"],
                inputs["rotations"],
                settings.scale_modifier,
                inputs["cov3Ds_precomp"],
                settings.viewmatrix,
                settings.projmatrix,
                settings.tanfovx,
                settings.tanfovy,
                settings.image_height,
                settings.image_width,
                inputs["sh"],
                settings.sh_degree,
                settings.campos,
                settings.prefiltered,
                settings.debug,
            )
            n_pair, color, radii, kernel_times, _, _, _ = (
                raster_module._C.rasterize_gaussians(*direct_args)
            )
            torch.cuda.synchronize()
            clamped = color.clamp(0.0, 1.0).detach().cpu().numpy()
            rows.append(
                {
                    "run_id": args.run_id,
                    "variant": args.variant,
                    "scene": args.scene,
                    "view_id": view.split_index,
                    "camera_uid": view.uid,
                    "iteration": args.iteration,
                    "width": args.width,
                    "height": args.height,
                    "n_resident": int(inputs["means3D"].shape[0]),
                    "n_pair": int(n_pair),
                    "kernel_ms_single_pass": float(kernel_times[0].item()),
                    "image_sha256": hashlib.sha256(
                        clamped.tobytes(order="C")
                    ).hexdigest(),
                    "radii_nonzero": int((radii > 0).sum().item()),
                }
            )

    with (args.out_dir / "pair_counts.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metadata = {
        "experiment": "localgs_pair_counts_r1",
        "run_id": args.run_id,
        "variant": args.variant,
        "scene": args.scene,
        "test_view_count": test_view_count,
        "selected_test_indices": [view.split_index for view in views],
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
        "forward_source_sha256": sha256_file(
            args.source_root / "cuda_rasterizer" / "forward.cu"
        ),
        "extension": str(extension_path),
        "extension_sha256": sha256_file(extension_path),
        "model_sha256": sha256_file(model_path),
        "counter_semantics": {
            "n_pair": "num_rendered returned by repository C++ forward after tile association scan"
        },
        "argv": sys.argv,
    }
    (args.out_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()

