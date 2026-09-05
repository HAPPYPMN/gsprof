#!/usr/bin/env python3
"""Evaluate every backend image with one frozen PSNR/SSIM/LPIPS pipeline."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def tensor(path: Path, width: int, height: int, resize: bool) -> torch.Tensor:
    image = Image.open(path).convert("RGB")
    if resize:
        image = image.resize((width, height), Image.Resampling.LANCZOS)
    array = np.asarray(image, dtype=np.float32) / 255.0
    if array.shape != (height, width, 3):
        raise RuntimeError(f"unexpected image shape for {path}: {array.shape}")
    return torch.from_numpy(array).permute(2, 0, 1).cuda()


def load_ssim(path: Path):
    spec = importlib.util.spec_from_file_location("fig8_loss_utils", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.ssim


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--ssim-source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    import lpips

    width, height = 800, 446
    cameras = json.loads((args.model / "cameras.json").read_text())
    directories = {
        "Graphdeco": "graphdeco_formal_samegpu_r2",
        "gsplat": "gsplat_formal_samegpu_r3",
        "FlashGS": "flashgs_formal_samegpu_r2",
        "StopThePop": "stopthepop_formal_samegpu_r2",
        "Speedy-Splat": "speedy_formal_samegpu_r2",
    }
    ssim_fn = load_ssim(args.ssim_source)
    lpips_model = lpips.LPIPS(net="alex").cuda().eval()
    rows = []
    with torch.no_grad():
        for backend, directory in directories.items():
            for view in range(4):
                image_name = cameras[view]["img_name"]
                render_path = args.results_root / directory / "images" / f"{view:02d}.ppm"
                gt_path = args.source / "images" / f"{image_name}.jpg"
                render = tensor(render_path, width, height, resize=False).clamp(0, 1)
                gt = tensor(gt_path, width, height, resize=True)
                mse = float(torch.mean((render - gt) ** 2).item())
                psnr = -10.0 * math.log10(max(mse, 1e-12))
                ssim = float(ssim_fn(render[None], gt[None]).item())
                lpips_value = float(lpips_model(render[None].mul(2).sub(1), gt[None].mul(2).sub(1)).item())
                rows.append(
                    {
                        "backend": backend,
                        "view": view,
                        "image_name": image_name,
                        "psnr": psnr,
                        "ssim": ssim,
                        "lpips": lpips_value,
                        "render_path": str(render_path),
                        "gt_path": str(gt_path),
                    }
                )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(args.output)


if __name__ == "__main__":
    main()
