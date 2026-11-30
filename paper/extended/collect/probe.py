"""Single-GPU renderer probes. Readers supply their scene assets using GSPROF_ASSETS."""

import argparse
import csv
import importlib.util
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation, Slerp
import torch

ROOT = Path(os.environ.get("GSPROF_ASSETS", ".")).resolve()
SSIM_SOURCE = (
    Path(__file__).resolve().parents[2]
    / "collection/reference/loader/utils/loss_utils.py"
)
from plyfile import PlyData
from gsplat import rasterization
from diff_gaussian_rasterization import _C

STAGES = ("projection", "scan", "materialize", "sort", "range", "raster")
MIB = 2**20


def write_row(path, row):
    exists = path.exists()
    with path.open("a", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def poses(records, anchor_ids, steps, width):
    anchors = [records[i] for i in anchor_ids]
    times = np.arange(len(anchors))
    rot = Slerp(times, Rotation.from_matrix([x["rotation"] for x in anchors]))
    out = []
    for i, t in enumerate(np.linspace(0, times[-1], steps * (len(anchors) - 1) + 1)):
        lo = min(int(t), len(anchors) - 2)
        a, b = anchors[lo : lo + 2]
        u = t - lo
        position = (1 - u) * np.array(a["position"]) + u * np.array(b["position"])
        h = round(width * a["height"] / a["width"])
        fx = width * ((1 - u) * a["fx"] / a["width"] + u * b["fx"] / b["width"])
        fy = h * ((1 - u) * a["fy"] / a["height"] + u * b["fy"] / b["height"])
        c2w = np.eye(4)
        c2w[:3, :3], c2w[:3, 3] = rot(t).as_matrix(), position
        v = torch.tensor(np.linalg.inv(c2w), dtype=torch.float32, device="cuda")
        K = torch.tensor(
            [[fx, 0, width / 2], [0, fy, h / 2], [0, 0, 1]],
            dtype=torch.float32,
            device="cuda",
        )
        proj = torch.tensor(
            [
                [2 * fx / width, 0, 0, 0],
                [0, 2 * fy / h, 0, 0],
                [0, 0, 100 / 99.99, -1 / 99.99],
                [0, 0, 1, 0],
            ],
            dtype=torch.float32,
            device="cuda",
        )
        out.append(
            dict(
                w=width,
                h=h,
                V=v[None],
                K=K[None],
                view=v.T.contiguous(),
                proj=(proj @ v).T.contiguous(),
                tx=width / (2 * fx),
                ty=h / (2 * fy),
                center=torch.tensor(position, dtype=torch.float32, device="cuda"),
                frame=i,
                photo=anchors[round(t)]["img_name"] if i % steps == 0 else "",
                coord=t,
            )
        )
    return out


def ground_truth(scene, cam):
    folder = ROOT / "data" / scene / "images"
    selected = next(
        p
        for p in folder.glob(cam["photo"] + ".*")
        if p.suffix.lower() in (".jpg", ".jpeg", ".png")
    )
    with Image.open(selected) as im:
        a = np.asarray(
            im.convert("RGB").resize((cam["w"], cam["h"]), Image.Resampling.LANCZOS)
        ).copy()
    return torch.from_numpy(a).cuda().permute(2, 0, 1).float() / 255


def quality_model():
    import lpips

    path = SSIM_SOURCE
    spec = importlib.util.spec_from_file_location("metrics_ssim", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    alex = lpips.LPIPS(net="alex").cuda().eval()

    def scores(image, gt):
        x = image.clamp(0, 1)[None]
        y = gt[None]
        mse = (x - y).square().mean().item()
        return (
            -10 * math.log10(max(mse, 1e-20)),
            module.ssim(x, y).item(),
            alex(2 * x - 1, 2 * y - 1).item(),
        )

    return scores


class Engine:
    def __init__(self, ply):
        # Shipped Graphdeco PLYs have homogeneous float32 vertex fields.
        # Read the interleaved file once, then lay out each resident tensor on GPU.
        vertex = PlyData.read(ply).elements[0].data
        names = list(vertex.dtype.names)
        assert all(vertex.dtype.fields[n][0] == np.float32 for n in names)
        raw = torch.from_numpy(
            vertex.view(np.float32).reshape(len(vertex), len(names)).copy()
        ).cuda()

        def columns(keys):
            return raw[:, [names.index(k) for k in keys]].contiguous()

        self.xyz = columns(["x", "y", "z"])
        self.quat = torch.nn.functional.normalize(
            columns([f"rot_{i}" for i in range(4)])
        )
        self.scale = columns([f"scale_{i}" for i in range(3)]).exp()
        self.op = columns(["opacity"]).flatten().sigmoid()
        dc = columns([f"f_dc_{i}" for i in range(3)])[:, None, :]
        rest = (
            columns([f"f_rest_{i}" for i in range(45)])
            .reshape(-1, 3, 15)
            .transpose(1, 2)
        )
        self.sh = torch.cat([dc, rest], dim=1)
        self.bg = torch.zeros(3, device="cuda")
        self.empty = torch.empty(0, device="cuda")
        self.dc = None
        self.half = None

    def ref_args(self, c):
        return (
            self.bg,
            self.xyz,
            self.empty,
            self.op[:, None],
            self.scale,
            self.quat,
            1.0,
            self.empty,
            c["view"],
            c["proj"],
            c["tx"],
            c["ty"],
            c["h"],
            c["w"],
            self.sh,
            3,
            c["center"],
            False,
            False,
        )

    def ref(self, c):
        return _C.rasterize_gaussians(*self.ref_args(c))

    def gs(self, c, mode):
        degree = 0 if "dc" in mode else 3
        coefs = self.dc if "thin" in mode else self.sh
        if "half" in mode:
            coefs = self.half.float()
        opts = dict(
            sh_degree=degree,
            packed="dense" not in mode,
            tile_size=16,
            backgrounds=None,
            rasterize_mode="antialiased" if mode == "aa" else "classic",
        )
        if mode == "clip":
            opts["radius_clip"] = 2.0
        return rasterization(
            self.xyz,
            self.quat,
            self.scale,
            self.op,
            coefs,
            c["V"],
            c["K"],
            c["w"],
            c["h"],
            near_plane=0.01,
            far_plane=100.0,
            **opts,
        )

    def image(self, out, mode):
        return out[1] if mode == "graph" else out[0][0].permute(2, 0, 1)

    def counts(self, out, mode):
        if mode == "graph":
            return (out[2] > 0).sum().item(), out[0], None
        meta = out[2]
        return (
            (meta["tiles_per_gauss"] > 0).sum().item(),
            meta["isect_ids"].numel(),
            (
                int(meta["gaussian_ids"].numel())
                if meta.get("gaussian_ids") is not None
                else None
            ),
        )


def main(a):
    dest = Path(a.out)
    dest.mkdir(parents=True, exist_ok=False)
    scene_dir = ROOT / "model" / a.scene
    ply = scene_dir / "point_cloud/iteration_30000/point_cloud.ply"
    eng = Engine(ply)
    records = json.loads((scene_dir / "cameras.json").read_text())
    ids = [int(v) for v in a.anchors.split(",")]
    path = poses(records, ids, a.steps, a.width)
    modes = a.modes.split(",")
    if any("thin" in m for m in modes):
        eng.dc = eng.sh[:, :1, :].contiguous()
    if any("half" in m for m in modes):
        eng.half = eng.sh.half()
    sources = {
        "ply": str(ply),
        "disk_bytes": ply.stat().st_size,
        "resident": eng.xyz.shape[0],
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "graph_module": _C.__file__,
        "camera_anchors": ids,
        "args": vars(a),
        "photo_names": [c["photo"] for c in path if c["photo"]],
    }
    (dest / "manifest.json").write_text(json.dumps(sources, indent=2))
    print("loaded", a.scene, eng.xyz.shape[0], "path", len(path), flush=True)
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    def draw(c, m):
        return eng.ref(c) if m == "graph" else eng.gs(c, m)

    for m in modes:
        for k in range(a.warm):
            draw(path[k % len(path)], m)
    torch.cuda.synchronize()
    for rep in range(a.reps):
        order = modes.copy()
        random.shuffle(order)
        for m in order:
            for c in path:
                tic = time.perf_counter_ns()
                start.record()
                out = draw(c, m)
                end.record()
                end.synchronize()
                wall = (time.perf_counter_ns() - tic) / 1e6
                gpu = start.elapsed_time(end)
                del out
                write_row(
                    dest / "timing.csv",
                    dict(rep=rep, mode=m, frame=c["frame"], gpu_ms=gpu, wall_ms=wall),
                )
    print("timing complete", flush=True)
    score = quality_model()
    for c in path:
        if c["frame"] % a.sample and not c["photo"]:
            continue
        ref = eng.ref(c)
        ref_image = ref[1].clone()
        del ref
        gt = ground_truth(a.scene, c) if c["photo"] else None
        images = {}
        for m in modes:
            torch.cuda.synchronize()
            allocated = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            out = draw(c, m)
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated()
            image = eng.image(out, m)
            active, pair, visible = eng.counts(out, m)
            assert (
                torch.isfinite(image).all()
                and 0 <= active <= eng.xyz.shape[0]
                and pair >= active
            )
            delta = (image - ref_image).abs()
            metrics = score(image, gt) if gt is not None else ("", "", "")
            identical = ""
            if m in ("packed", "dc_pad"):
                images[m] = image.clone()
            if m == "dc_thin" and "dc_pad" in images:
                identical = (image - images["dc_pad"]).abs().max().item()
            if m == "dense" and "packed" in images:
                identical = (image - images["packed"]).abs().max().item()
            write_row(
                dest / "quality.csv",
                dict(
                    mode=m,
                    frame=c["frame"],
                    photo=c["photo"],
                    n_active=active,
                    n_pair=pair,
                    projected_entries=visible,
                    psnr=metrics[0],
                    ssim=metrics[1],
                    lpips=metrics[2],
                    graph_mae=delta.mean().item(),
                    graph_max=delta.max().item(),
                    paired_max=identical,
                    base_alloc_mib=allocated / MIB,
                    incremental_peak_mib=(peak - allocated) / MIB,
                ),
            )
            del out, image, delta
        if a.counters:
            args = eng.ref_args(c)
            val = _C.rasterize_gaussians_instrumented(*args, True, False)
            pair, img, radii, flags, pix, tiles, _ = val
            candidate, neval, nblend = (
                pix.reshape(3, -1).sum(1, dtype=torch.int64).tolist()
            )
            t = tiles.flatten().float()
            assert (
                int(pair) == int(t.sum(dtype=torch.int64))
                and candidate >= neval >= nblend >= 0
            )
            assert torch.equal(img, ref_image)
            targs = {n: [] for n in STAGES}
            for _ in range(3):
                times = _C.rasterize_gaussians_instrumented(*args, False, True)[
                    -1
                ].tolist()
                for n, value in zip(STAGES, times):
                    targs[n].append(value)
            write_row(
                dest / "graph_counts.csv",
                dict(
                    frame=c["frame"],
                    n_resident=eng.xyz.shape[0],
                    n_active=int(flags[1].sum(dtype=torch.int64)),
                    n_pair=pair,
                    n_eval=neval,
                    n_blend=nblend,
                    tile_p95_mean=float(torch.quantile(t, 0.95) / t.mean()),
                    parity=bool(torch.equal(img, ref_image)),
                    **{n + "_ms": float(np.median(v)) for n, v in targs.items()},
                ),
            )
    print("DONE", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--scene", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--width", type=int, required=True)
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--anchors", default="0,1,2")
    p.add_argument("--modes", required=True)
    p.add_argument("--sample", type=int, default=4)
    p.add_argument("--seed", type=int, default=467)
    p.add_argument("--warm", type=int, default=6)
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--counters", action="store_true")
    with torch.inference_mode():
        main(p.parse_args())
