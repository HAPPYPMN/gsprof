"""Measure all five Table 6 modes on specified held-out paths, or score the official test photos."""

import csv
import json
import math
import os
import random
import statistics
import sys
from pathlib import Path

import torch

import probe
from indexed_sh import make_variant

MODES = ("packed", "dense", "indexed", "clip", "clip_indexed")


def save(folder, name, rows):
    with (folder / name).open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def quantile(values, q):
    values = sorted(values)
    t = (len(values) - 1) * q
    a = int(t)
    return values[a] + (t - a) * (values[min(a + 1, len(values) - 1)] - values[a])


@torch.inference_mode()
def main(scene, width, kind, ids, out):
    width = int(width)
    ids = list(map(int, ids.split(",")))
    folder = probe.ROOT / "model" / scene
    records = json.loads((folder / "cameras.json").read_text())
    held = sorted(r["img_name"] for r in records)[::8]
    assert [r["img_name"] for r in records[: len(held)]] == held
    assert len(set(ids)) == len(ids) and all(0 <= i < len(held) for i in ids)
    assert (kind == "photos" and ids == list(range(len(held)))) or (
        kind == "route" and len(ids) == 5
    )
    cams = probe.poses(records, ids, 1 if kind == "photos" else 24, width)
    engine = probe.Engine(folder / "point_cloud/iteration_30000/point_cloud.ply")
    indexed = make_variant()

    def draw(cam, m):
        fn = indexed if m in ("indexed", "clip_indexed") else probe.rasterization
        return fn(
            engine.xyz,
            engine.quat,
            engine.scale,
            engine.op,
            engine.sh,
            cam["V"],
            cam["K"],
            cam["w"],
            cam["h"],
            near_plane=0.01,
            far_plane=100.0,
            packed=m != "dense",
            sh_degree=3,
            tile_size=16,
            radius_clip=2.0 if m in ("clip", "clip_indexed") else 0.0,
        )

    out = Path(out)
    out.mkdir()
    geometry = []
    quality = []
    score = probe.quality_model() if kind == "photos" else None
    for c in cams:
        gt = probe.ground_truth(scene, c) if score else None
        for ref, alt in (
            ("packed", "indexed"),
            ("clip", "clip_indexed"),
            ("dense", None),
        ):
            if alt is None and not score:
                continue
            raw = draw(c, ref)
            if score:

                def record(m, result):
                    ps, ss, lp = score(engine.image(result, m), gt)
                    assert all(math.isfinite(v) for v in (ps, ss, lp))
                    quality.append(
                        dict(
                            frame=c["frame"],
                            photo=c["photo"],
                            mode=m,
                            psnr=ps,
                            ssim=ss,
                            lpips=lp,
                        )
                    )

                record(ref, raw)
            if alt:
                other = draw(c, alt)
                delta = float((raw[0] - other[0]).abs().max())
                assert delta <= 1e-4 and all(
                    torch.equal(raw[2][k], other[2][k])
                    for k in (
                        "gaussian_ids",
                        "tiles_per_gauss",
                        "isect_ids",
                        "flatten_ids",
                        "isect_offsets",
                    )
                )
                geometry.append(
                    dict(
                        frame=c["frame"],
                        mode=alt,
                        max_abs=delta,
                        pairs=raw[2]["isect_ids"].numel(),
                    )
                )
                if score:
                    record(alt, other)
                del other
            del raw
    save(out, "geometry.csv", geometry)
    if score:
        assert len(quality) == len(held) * 5
        save(out, "quality.csv", quality)
        passing = []
        for frame in range(len(cams)):
            part = {r["mode"]: r for r in quality if r["frame"] == frame}
            ref = part["packed"]
            for m, r in part.items():
                passing.append(
                    dict(
                        photo=r["photo"],
                        mode=m,
                        psnr_loss=ref["psnr"] - r["psnr"],
                        ssim_loss=ref["ssim"] - r["ssim"],
                        lpips_increase=r["lpips"] - ref["lpips"],
                        passed=ref["psnr"] - r["psnr"] <= 0.2
                        and ref["ssim"] - r["ssim"] <= 0.005
                        and r["lpips"] - ref["lpips"] <= 0.01,
                    )
                )
        save(out, "gates.csv", passing)
    else:
        assert len(cams) == 97
        for m in MODES:
            for i in range(12):
                draw(cams[i], m)
        torch.cuda.synchronize()
        start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        rng = random.Random(467 + ids[0])
        rows = []
        for rep in range(30):
            for c in cams:
                order = list(MODES)
                rng.shuffle(order)
                for m in order:
                    start.record()
                    result = draw(c, m)
                    end.record()
                    end.synchronize()
                    ms = start.elapsed_time(end)
                    del result
                    assert math.isfinite(ms) and 0 < ms < 60000
                    rows.append(dict(rep=rep, frame=c["frame"], mode=m, gpu_ms=ms))
        assert len(rows) == 97 * 5 * 30
        save(out, "timing.csv", rows)
        by = {(m, i): [] for m in MODES for i in range(97)}
        for r in rows:
            by[r["mode"], r["frame"]].append(r["gpu_ms"])
        summary = []
        for m in MODES:
            med = [statistics.median(by[m, i]) for i in range(97)]
            summary.append(
                dict(
                    mode=m,
                    p50_ms=quantile(med, 0.5),
                    p95_ms=quantile(med, 0.95),
                    p99_ms=quantile(med, 0.99),
                    over120=sum(ms > 1000 / 120 for ms in med),
                )
            )
        save(out, "per_route.csv", summary)
    (out / "manifest.json").write_text(
        json.dumps(
            dict(
                scene=scene,
                iteration=30000,
                kind=kind,
                width=width,
                height=cams[0]["h"],
                gpu=os.environ["CUDA_VISIBLE_DEVICES"],
                torch=torch.__version__,
                cuda=torch.version.cuda,
                ids=ids,
                photographs=[c["photo"] for c in cams if c["photo"]],
                frames=len(cams),
                modes=MODES,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
