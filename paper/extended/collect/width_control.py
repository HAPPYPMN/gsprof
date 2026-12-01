"""SH0 and SH3 physical attribute widths. Compare each indexed path with its same-degree packed reference."""

import csv
import inspect
import json
from pathlib import Path
import random
import sys
import torch
import triton
import triton.language as tl
import probe
import gsplat.rendering as gs
from indexed_sh import make_variant


@triton.jit
def _indexed_dc(coefs, ids, radii, out, size, BLOCK: tl.constexpr):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ch = tl.arange(0, 4)
    valid = row < size
    gid = tl.load(ids + row, valid, 0).to(tl.int64)
    active = (tl.load(radii + 2 * row, valid, 0) > 0) & (
        tl.load(radii + 2 * row + 1, valid, 0) > 0
    )
    rgb = 0.2820947917738781 * tl.load(
        coefs + 3 * gid[:, None] + ch[None, :], valid[:, None] & (ch[None, :] < 3), 0
    )
    tl.store(
        out + 3 * row[:, None] + ch[None, :],
        tl.where(active[:, None], rgb, 0.0),
        valid[:, None] & (ch[None, :] < 3),
    )


def dc(coefs, ids, radii):
    assert coefs.is_contiguous() and coefs.shape[1:] == (1, 3) and radii.is_contiguous()
    val = torch.empty((ids.numel(), 3), device=coefs.device, dtype=coefs.dtype)
    if ids.numel():
        _indexed_dc[(triton.cdiv(ids.numel(), 16),)](
            coefs, ids, radii, val, ids.numel(), 16, num_warps=4
        )
    return val


def indexed0():
    src = inspect.getsource(gs.rasterization)
    first = src.index("            dirs = (", src.index("# Colors are SH coefficients"))
    last = src.index("        else:\n            dirs = means[", first)
    assert "shs = colors.view(B, N, -1, 3)[batch_ids, gaussian_ids]" in src[first:last]
    src = (
        src[:first]
        + "            assert sh_degree == 0 and B == C == 1\n            colors = dc(colors, gaussian_ids, radii)\n"
        + src[last:]
    )
    env = dict(gs.__dict__, dc=dc)
    exec(compile(src, "<indexed0>", "exec"), env)
    return env["rasterization"]


@torch.inference_mode()
def main(scene, width, out):
    out.mkdir(parents=True, exist_ok=False)
    model = probe.ROOT / "model" / scene
    e = probe.Engine(model / "point_cloud/iteration_30000/point_cloud.ply")
    route = probe.poses(
        json.loads((model / "cameras.json").read_text()), [0, 3, 6, 9, 12], 24, width
    )
    coefs = {0: e.sh[:, :1, :].contiguous(), 3: e.sh}
    fns = {0: indexed0(), 3: make_variant()}
    rng = random.Random(467)
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    for c in route[::24]:
        modes = [(d, m) for d in (0, 3) for m in ("packed", "indexed")]

        def draw(d, m):
            f = probe.rasterization if m == "packed" else fns[d]
            return f(
                e.xyz,
                e.quat,
                e.scale,
                e.op,
                coefs[d],
                c["V"],
                c["K"],
                c["w"],
                c["h"],
                near_plane=0.01,
                far_plane=100.0,
                tile_size=16,
                packed=True,
                sh_degree=d,
            )

        for d in (0, 3):
            a = draw(d, "packed")
            b = draw(d, "indexed")
            diff = (a[0] - b[0]).abs().max().item()
            equal = all(
                torch.equal(a[2][k], b[2][k])
                for k in (
                    "gaussian_ids",
                    "tiles_per_gauss",
                    "isect_ids",
                    "flatten_ids",
                    "isect_offsets",
                )
            )
            probe.write_row(
                out / "parity.csv",
                dict(
                    frame=c["frame"],
                    degree=d,
                    bytes_per_gaussian=coefs[d].stride(0) * 4,
                    max_abs=diff,
                    equal=equal,
                ),
            )
            assert equal and diff <= 1e-4
            del a, b
        for d, m in modes:
            for _ in range(12):
                draw(d, m)
        torch.cuda.synchronize()
        for rep in range(30):
            rng.shuffle(modes)
            for d, m in modes:
                start.record()
                o = draw(d, m)
                end.record()
                end.synchronize()
                ms = start.elapsed_time(end)
                del o
                assert ms > 0
                probe.write_row(
                    out / "timing.csv",
                    dict(
                        frame=c["frame"],
                        photo=c["photo"],
                        degree=d,
                        mode=m,
                        rep=rep,
                        gpu_ms=ms,
                    ),
                )


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), Path(sys.argv[3]))
