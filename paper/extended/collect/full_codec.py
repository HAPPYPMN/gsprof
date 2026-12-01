"""CompGS author checkpoints on Truck. Effective codebook attributes use the official SH order."""

import argparse
import json
import pickletools
import random
import time
from pathlib import Path

import numpy as np
import torch
from plyfile import PlyData
import sys
from probe import (
    ROOT,
    MIB,
    ground_truth,
    poses,
    quality_model,
    rasterization,
    write_row,
)


def load(folder, prune):
    header = (folder / "kmeans_args.npy").read_bytes()
    payload = header[10 + int.from_bytes(header[8:10], "little") :]
    ops = [(op.name, v) for op, v, _ in pickletools.genops(payload)]
    symbols = [v for _, v in ops if isinstance(v, str)]
    keys = symbols[symbols.index("params") + 1 : symbols.index("n_bits")]
    assert keys == ["sh", "dc", "rot", "scale"]

    def integer_after(name):
        pos = next(i for i, (_, v) in enumerate(ops) if v == name)
        return next(v for tag, v in ops[pos + 1 :] if tag.startswith("BININT"))

    bits = integer_after("n_bits")
    total = integer_after("total_len")
    raw = np.fromfile(folder / "kmeans_inds.bin", dtype=np.uint8)
    bits_flat = np.unpackbits(raw)[:total].reshape(-1, bits)
    ids = np.empty(len(bits_flat), np.int32)
    weights = 1 << np.arange(bits - 1, -1, -1, dtype=np.int32)
    for lo in range(0, len(ids), 100000):
        ids[lo : lo + 100000] = bits_flat[lo : lo + 100000] @ weights
    centers = torch.load(
        folder / "kmeans_centers.pth", map_location="cpu", weights_only=True
    )
    centers = {k: t.float().contiguous().cuda() for k, t in centers.items()}
    ind = torch.from_numpy(ids.reshape(4, -1)).cuda()
    v = PlyData.read(folder / "point_cloud.ply").elements[0].data
    xyz = torch.tensor(np.stack([v[k] for k in ("x", "y", "z")], 1), device="cuda")
    opacity = torch.from_numpy(np.array(v["opacity"])).cuda().sigmoid()
    assert ind.shape[1] == len(v)
    for j, k in enumerate(keys):
        assert int(ind[j].max()) < len(centers[k])
    if prune:
        keep = opacity >= 1 / 255
        xyz, opacity, ind = xyz[keep], opacity[keep], ind[:, keep].contiguous()

    def decode():
        sh = torch.cat(
            [
                centers["dc"][ind[1]][:, None, :],
                centers["sh"][ind[0]].reshape(-1, 15, 3),
            ],
            1,
        )
        return (
            torch.nn.functional.normalize(centers["rot"][ind[2]]),
            centers["scale"][ind[3]].exp(),
            sh,
        )

    return xyz, opacity, ind, centers, decode


def main(a):
    folder = Path(a.model)
    dest = Path(a.out)
    dest.mkdir(parents=True, exist_ok=False)
    xyz, op, ids, centers, decode = load(folder, a.prune)
    disk = sum(
        (folder / k).stat().st_size
        for k in (
            "kmeans_args.npy",
            "point_cloud.ply",
            "kmeans_inds.bin",
            "kmeans_centers.pth",
        )
    )
    csvs = json.loads((ROOT / "model/truck/cameras.json").read_text())
    selected = np.linspace(0, len(csvs) - 1, a.views, dtype=int).tolist()
    assert len(set(selected)) == a.views
    cams = poses(csvs, selected, 1, a.width)
    official = json.loads((folder / "cameras.json").read_text())
    byname = {c["img_name"]: c for c in official}
    for ci in (csvs[i] for i in selected):
        orig = byname[ci["img_name"]]
        for field in ["rotation", "position", "fx", "fy"]:
            assert np.allclose(ci[field], orig[field], atol=1e-5)
    evaluate = quality_model()
    cached = decode()

    def tensor_bytes(xs):
        return sum(t.numel() * t.element_size() for t in xs)

    data = {
        "paper": "CompGS",
        "disk_bytes": disk,
        "prune_opacity_under_1_over_255": a.prune,
        "n": len(xyz),
        "centers": {k: list(v.shape) for k, v in centers.items()},
        "resident_decoded_bytes": tensor_bytes([xyz, op, *cached]),
        "resident_indexed_bytes": tensor_bytes([xyz, op, ids, *centers.values()]),
        "index_dtype": str(ids.dtype),
        "width": a.width,
        "camera_indices": selected,
    }
    (dest / "manifest.json").write_text(json.dumps(data, indent=2))

    def render(c, params):
        q, s, sh = params
        return rasterization(
            xyz,
            q,
            s,
            op,
            sh,
            c["V"],
            c["K"],
            c["w"],
            c["h"],
            near_plane=0.01,
            far_plane=100.0,
            sh_degree=3,
            packed=True,
        )

    random.seed(467)
    for c in cams:
        gt = ground_truth("truck", c)
        ref = render(c, cached)[0].clone()
        for m in ["once", "per_frame"]:
            for _ in range(6):
                render(c, cached if m == "once" else decode())
        order = ["once", "per_frame"] * 20
        random.shuffle(order)
        for i, m in enumerate(order):
            torch.cuda.synchronize()
            before = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            begin, mid, end = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
            tic = time.perf_counter_ns()
            begin.record()
            params = cached if m == "once" else decode()
            mid.record()
            out = render(c, params)
            end.record()
            end.synchronize()
            wall = (time.perf_counter_ns() - tic) / 1e6
            write_row(
                dest / "timing.csv",
                dict(
                    view=c["frame"],
                    mode=m,
                    rep=i,
                    gpu_ms=begin.elapsed_time(end),
                    decode_ms=begin.elapsed_time(mid),
                    wall_ms=wall,
                    workspace_mib=(torch.cuda.max_memory_allocated() - before) / MIB,
                ),
            )
            del out, params
        for m in ["once", "per_frame"]:
            im, _, meta = render(c, cached if m == "once" else decode())
            assert torch.equal(im, ref)
            psnr, ssim, lpips = evaluate(im[0].permute(2, 0, 1), gt)
            write_row(
                dest / "quality.csv",
                dict(
                    view=c["frame"],
                    photo=c["photo"],
                    mode=m,
                    n_pair=meta["isect_ids"].numel(),
                    psnr=psnr,
                    ssim=ssim,
                    lpips=lpips,
                    mode_pixel_max=0,
                ),
            )
    print("DONE", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--prune", action="store_true")
    p.add_argument("--views", type=int, required=True)
    p.add_argument("--width", type=int, required=True)
    with torch.inference_mode():
        main(p.parse_args())
