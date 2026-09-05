import argparse
import csv
import hashlib
import json
import math
import os
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def make_parser(backend):
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--iteration", type=int, default=30000)
    p.add_argument("--resolution", type=int, default=800)
    p.add_argument("--height", type=int, default=446)
    p.add_argument("--views", default="0,1,2,3")
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--repeats", type=int, default=30)
    p.add_argument("--output", required=True)
    p.set_defaults(backend=backend)
    return p


def setup(args):
    args.view_ids = [int(x) for x in args.views.split(",")]
    args.output = Path(args.output)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "images").mkdir()
    return args


def sha_u8_chw(image):
    x = (image.detach().float().clamp(0, 1) * 255 + .5).to(torch.uint8).cpu().contiguous().numpy()
    return hashlib.sha256(x.tobytes()).hexdigest()


def canonical_gt(source, image_name, width, height, device="cuda"):
    p = Path(source) / "images" / f"{image_name}.jpg"
    arr = np.asarray(Image.open(p).convert("RGB").resize((width, height)), dtype=np.uint8).copy()
    return torch.from_numpy(arr).permute(2, 0, 1).float().to(device) / 255.0


def quality(image, gt):
    image = image.detach().float().clamp(0, 1)
    mse = torch.mean((image - gt) ** 2).item()
    psnr = -10 * math.log10(mse)
    if not math.isfinite(psnr) or psnr < 10:
        raise RuntimeError(f"quality gate failed psnr={psnr}")
    return {"mse": mse, "psnr_db": psnr, "render_sha256_u8": sha_u8_chw(image), "gt_sha256_u8": sha_u8_chw(gt)}


def save_ppm(image, path):
    x = (image.detach().float().clamp(0, 1) * 255 + .5).to(torch.uint8).permute(1, 2, 0).cpu().contiguous().numpy()
    with open(path, "wb") as f:
        f.write(f"P6\n{x.shape[1]} {x.shape[0]}\n255\n".encode("ascii")); f.write(x.tobytes())


def measure_repeats(render_once, extract, warmup, repeats, backend, view_id, image_name):
    for _ in range(warmup):
        render_once()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    raw, last_payload = [], None
    for repeat in range(repeats):
        ncu_capture = os.environ.get("FIG8_NCU_CAPTURE") == "1" and repeat == 0
        if ncu_capture:
            torch.cuda.cudart().cudaProfilerStart()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        wall0 = time.perf_counter_ns()
        start.record()
        output = render_once()
        end.record()
        torch.cuda.synchronize()
        if ncu_capture:
            torch.cuda.cudart().cudaProfilerStop()
        wall1 = time.perf_counter_ns()
        last_payload = extract(output)
        raw.append({"backend": backend, "view_index": view_id, "image_name": image_name, "repeat_index": repeat,
                    "gpu_ms": start.elapsed_time(end), "sync_wall_ms": (wall1 - wall0) / 1e6,
                    "active_count": last_payload.get("active_count", "unavailable"),
                    "pair_count": last_payload.get("pair_count", "unavailable")})
    return raw, last_payload, {"peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
                               "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20}


def percentile(values, p):
    return float(np.percentile(np.asarray(values, dtype=np.float64), p))


def finalize(args, manifest, all_raw, views):
    with open(args.output / "raw_repeats.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_raw[0].keys())); w.writeheader(); w.writerows(all_raw)
    with open(args.output / "per_view.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(views[0].keys())); w.writeheader(); w.writerows(views)
    with open(args.output / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
    print(json.dumps({"manifest": manifest, "per_view": views, "raw_rows": len(all_raw)}, indent=2, sort_keys=True))


def view_summary(raw, payload, memory, q):
    gpu = [r["gpu_ms"] for r in raw]; wall = [r["sync_wall_ms"] for r in raw]
    return {"view_index": raw[0]["view_index"], "image_name": raw[0]["image_name"],
            "gaussian_count": payload["gaussian_count"], "active_count": payload.get("active_count", "unavailable"),
            "pair_count": payload.get("pair_count", "unavailable"),
            "gpu_ms_mean": statistics.fmean(gpu), "gpu_ms_median": statistics.median(gpu), "gpu_ms_p95": percentile(gpu, 95),
            "wall_ms_mean": statistics.fmean(wall), "wall_ms_median": statistics.median(wall), "wall_ms_p95": percentile(wall, 95),
            **memory, **q}


def base_manifest(args, commit, extension_commit, semantics):
    ply = Path(args.model) / "point_cloud" / f"iteration_{args.iteration}" / "point_cloud.ply"
    return {"backend": args.backend, "classification": "same-model renderer-only", "commit": commit,
            "extension_commit": extension_commit, "source": args.source, "model": args.model,
            "stored_bytes": ply.stat().st_size, "resolution": [args.resolution, args.height], "view_indices": args.view_ids,
            "warmup_count": args.warmup, "warmup_excluded_from_raw": True, "repeat_count_per_view": args.repeats,
            "raw_timing_rows_expected": len(args.view_ids) * args.repeats, "timing_boundary": "each repeat independently: wall_start; cuda_start.record; render; cuda_end.record; cuda.synchronize; wall_end",
            "device": torch.cuda.get_device_name(), "torch": torch.__version__, "cuda": torch.version.cuda,
            "field_semantics": semantics, "unavailable": ["evaluated_contributions", "blended_contributions", "sort_time", "dram_bytes_ncu_permission_blocked"]}
