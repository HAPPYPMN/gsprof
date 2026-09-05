#!/usr/bin/env python3
"""FlashGS same-input smoke/counter/timing adapter.

The upstream pybind wrapper dereferences camera and background tensors on the
host. They must therefore remain CPU tensors; scene and output buffers are CUDA
tensors. This distinction fixes the legacy adapter's first-render segfault.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


COMMIT = "cdfc4e4002318423eda356eed02df8e01fa32cb6"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--iteration", type=int, default=30000)
    parser.add_argument("--width", type=int, default=800)
    parser.add_argument("--height", type=int, default=446)
    parser.add_argument("--views", type=int, nargs="+", default=[0])
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--max-pairs", type=int, default=2**23)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_ppm(image: torch.Tensor, path: Path) -> None:
    array = image.detach().clamp(0, 1).mul(255).byte().cpu().numpy()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        handle.write(f"P6\n{array.shape[1]} {array.shape[0]}\n255\n".encode())
        handle.write(np.ascontiguousarray(array).tobytes())


def ground_truth(source: Path, name: str, width: int, height: int) -> torch.Tensor:
    array = np.asarray(Image.open(source / "images" / f"{name}.jpg").convert("RGB"), dtype=np.uint8).copy()
    tensor = torch.from_numpy(array).permute(2, 0, 1).float()[None] / 255.0
    return F.interpolate(tensor, size=(height, width), mode="bilinear", align_corners=False, antialias=True)[0].cuda()


def event_time(call) -> tuple[float, object]:
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    result = call()
    end.record()
    torch.cuda.synchronize()
    return float(start.elapsed_time(end)), result


class Scene:
    def __init__(self, ply: Path):
        import flash_gaussian_splatting as flashgs

        count, position, shs, opacity, cov3d = flashgs.ops.loadPly(str(ply))
        self.count = int(count)
        self.position = position.cuda()
        self.shs = shs.cuda()
        self.opacity = opacity.cuda()
        self.cov3d = cov3d.cuda()


class Rasterizer:
    def __init__(self, scene: Scene, width: int, height: int, max_pairs: int):
        import flash_gaussian_splatting as flashgs

        self.ops = flashgs.ops
        self.width = width
        self.height = height
        self.max_pairs = max_pairs
        tiles = math.ceil(width / 16) * math.ceil(height / 16)
        self.keys_unsorted = torch.empty(max_pairs, device="cuda", dtype=torch.int64)
        self.values_unsorted = torch.empty(max_pairs, device="cuda", dtype=torch.int32)
        self.keys_sorted = torch.empty(max_pairs, device="cuda", dtype=torch.int64)
        self.values_sorted = torch.empty(max_pairs, device="cuda", dtype=torch.int32)
        self.sort_space = torch.empty(self.ops.get_sort_buffer_size(max_pairs), device="cuda", dtype=torch.int8)
        self.ranges = torch.zeros((tiles, 2), device="cuda", dtype=torch.int32)
        self.offset = torch.zeros(1, device="cuda", dtype=torch.int32)
        self.xy = torch.zeros((scene.count, 2), device="cuda", dtype=torch.float32)
        self.rgb_depth = torch.zeros((scene.count, 4), device="cuda", dtype=torch.float32)
        self.conic = torch.zeros((scene.count, 4), device="cuda", dtype=torch.float32)
        # Upstream pybind.cpp reads these pointers on the host.
        self.background = torch.zeros(3, dtype=torch.float32, device="cpu")

    def preprocess(self, scene: Scene, camera: dict) -> None:
        self.offset.zero_()
        self.ops.preprocess(
            scene.position, scene.shs, scene.opacity, scene.cov3d,
            self.width, self.height, 16, 16,
            camera["position"], camera["rotation"], camera["fx"], camera["fy"],
            100.0, 0.01, self.xy, self.rgb_depth, self.conic,
            self.keys_unsorted, self.values_unsorted, self.offset,
        )

    def pair_count(self) -> int:
        count = int(self.offset.item())
        if count >= self.max_pairs:
            raise RuntimeError(f"FlashGS pair capacity exceeded: {count} >= {self.max_pairs}")
        return count

    def sort(self, count: int) -> None:
        self.ops.sort_gaussian(
            count, self.width, self.height, 16, 16, self.sort_space,
            self.keys_unsorted, self.values_unsorted, self.keys_sorted, self.values_sorted,
        )

    def render(self, count: int) -> torch.Tensor:
        # Upstream FlashGS writes the complete last 16x16 tile in its empty-tile
        # branch without checking the logical image height. Keep the logical
        # height passed to the kernel unchanged, but pad only the backing store
        # to the tile boundary and crop the returned view. This preserves the
        # 800x446 projection, pair list, launch grid, and retained pixels.
        padded_height = math.ceil(self.height / 16) * 16
        output = torch.zeros((padded_height, self.width, 3), device="cuda", dtype=torch.int8)
        self.ops.render_16x16(
            count, self.width, self.height, self.xy, self.rgb_depth, self.conic,
            self.keys_sorted, self.values_sorted, self.ranges, self.background, output,
        )
        return output[: self.height]

    def forward(self, scene: Scene, camera: dict) -> tuple[torch.Tensor, int]:
        self.preprocess(scene, camera)
        count = self.pair_count()
        self.sort(count)
        return self.render(count), count


def camera_from_json(entry: dict, width: int, height: int) -> dict:
    sx, sy = width / entry["width"], height / entry["height"]
    return {
        "position": torch.tensor(entry["position"], dtype=torch.float32, device="cpu"),
        "rotation": torch.tensor(entry["rotation"], dtype=torch.float32, device="cpu"),
        "fx": float(entry["fx"] * sx),
        "fy": float(entry["fy"] * sy),
    }


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    ply = args.model / "point_cloud" / f"iteration_{args.iteration}" / "point_cloud.ply"
    cameras_path = args.model / "cameras.json"
    cameras = json.loads(cameras_path.read_text(encoding="utf-8"))
    scene = Scene(ply)
    rasterizer = Rasterizer(scene, args.width, args.height, args.max_pairs)
    rows: list[dict] = []

    for view_index in args.views:
        entry = cameras[view_index]
        camera = camera_from_json(entry, args.width, args.height)
        for _ in range(args.warmup):
            rasterizer.forward(scene, camera)
        torch.cuda.synchronize()

        # Counter pass. Unique IDs in the final pair list give the exact set of
        # Gaussians that emitted at least one materialized pair.
        rasterizer.preprocess(scene, camera)
        torch.cuda.synchronize()
        pairs = rasterizer.pair_count()
        active = int(torch.unique(rasterizer.values_unsorted[:pairs]).numel())

        for repeat in range(args.repeats):
            torch.cuda.reset_peak_memory_stats()
            ncu_capture = os.environ.get("FIG8_NCU_CAPTURE") == "1" and repeat == 0
            if ncu_capture:
                torch.cuda.cudart().cudaProfilerStart()
            total_ms, result = event_time(lambda: rasterizer.forward(scene, camera))
            if ncu_capture:
                torch.cuda.cudart().cudaProfilerStop()
            output_raw, repeated_pairs = result
            peak_allocated = int(torch.cuda.max_memory_allocated())
            peak_reserved = int(torch.cuda.max_memory_reserved())
            if repeated_pairs != pairs:
                raise RuntimeError(f"non-deterministic pair count: {repeated_pairs} != {pairs}")

            # The three stages are timed in a separate, identically configured
            # pass so host extraction of the pair count cannot enter a stage.
            preprocess_ms, _ = event_time(lambda: rasterizer.preprocess(scene, camera))
            stage_pairs = rasterizer.pair_count()
            sorting_ms, _ = event_time(lambda: rasterizer.sort(stage_pairs))
            rasterization_ms, stage_output = event_time(lambda: rasterizer.render(stage_pairs))

            image = stage_output.view(torch.uint8).permute(2, 0, 1).float() / 255.0
            gt = ground_truth(args.source, entry["img_name"], args.width, args.height)
            mse = float(torch.mean((image - gt) ** 2).item())
            psnr = -10.0 * math.log10(max(mse, 1e-20))
            rows.append({
                "backend": "FlashGS",
                "view_index": view_index,
                "image_name": entry["img_name"],
                "repeat": repeat,
                "n_resident": scene.count,
                "n_active": active,
                "n_pair": pairs,
                "preprocess_binning_ms": preprocess_ms,
                "sorting_ms": sorting_ms,
                "rasterization_ms": rasterization_ms,
                "total_forward_ms": total_ms,
                "peak_allocated_bytes": peak_allocated,
                "peak_reserved_bytes": peak_reserved,
                "psnr_db": psnr,
            })
            if repeat == 0:
                save_ppm(image.permute(1, 2, 0), args.output / "images" / f"{view_index:02d}.ppm")

    fields = list(rows[0])
    with (args.output / "raw.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    manifest = {
        "backend": "FlashGS",
        "commit": COMMIT,
        "ply": str(ply),
        "ply_sha256": sha256(ply),
        "cameras_sha256": sha256(cameras_path),
        "views": args.views,
        "resolution": [args.width, args.height],
        "max_pairs": args.max_pairs,
        "warmup": args.warmup,
        "repeats": args.repeats,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "n_active_definition": "number of unique Gaussian IDs in values_unsorted[:n_pair] from an independent counter pass",
        "n_pair_definition": "official curr_offset after exact pair emission",
        "timing_note": "total and stages are separate CUDA-event passes; resident tensors; no I/O/quality in timed regions",
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
