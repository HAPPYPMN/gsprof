"""Matched anchor-0 timings and five independent NVTX-tagged CUDA traces."""

import argparse
import ast
import inspect
import json
import random
from pathlib import Path

import torch
import probe
import gsplat.rendering as gs
from indexed_sh import indexed
from materialized_sh import materialized


class StageRanges(ast.NodeTransformer):
    def visit_Assign(self, node):
        line = ast.unparse(node.value)
        lhs = ast.unparse(node.targets[0])
        name = None
        if "fully_fused_projection(" in line:
            name = "projection"
        elif line.startswith(("isect_tiles(", "isect_offset_encode(")):
            name = "sort_tiles"
        elif line.startswith("rasterize_to_pixels("):
            name = "raster"
        elif lhs == "opacities" and "gaussian_ids" in line:
            name = "opacity"
        elif lhs == "shs" and "gaussian_ids" in line:
            name = "sh_gather"
        elif lhs in ("dirs", "campos", "masks"):
            name = "view"
        elif line.startswith(("indexed(", "materialized(", "spherical_harmonics(")):
            name = "sh_eval"
        if not name:
            return node
        context = ast.Call(
            func=ast.Name(id="stage_range", ctx=ast.Load()),
            args=[ast.Constant("stage/" + name)],
            keywords=[],
        )
        return ast.copy_location(
            ast.With(
                items=[ast.withitem(context_expr=context, optional_vars=None)],
                body=[node],
            ),
            node,
        )


def build(mode, tagged):
    src = inspect.getsource(gs.rasterization)
    if mode != "packed":
        a = src.index("            dirs = (", src.index("# Colors are SH coefficients"))
        b = src.index("        else:\n            dirs = means[", a)
        block = src[a:b]
        assert "shs = colors.view(B, N, -1, 3)[batch_ids, gaussian_ids]" in block
        if mode == "indexed":
            insert = "            colors = indexed(means, colors, gaussian_ids, radii, campos)\n"
        else:
            insert = (
                "            shs = colors.view(B, N, -1, 3)[batch_ids, gaussian_ids]\n"
                "            colors = materialized(means, shs, gaussian_ids, radii, campos)\n"
            )
        src = src[:a] + insert + src[b:]
    tree = ast.parse(src)
    if tagged:
        tree = StageRanges().visit(tree)
    env = dict(
        gs.__dict__,
        indexed=indexed,
        materialized=materialized,
        stage_range=torch.cuda.nvtx.range,
    )
    exec(
        compile(ast.fix_missing_locations(tree), "<closure:" + mode + ">", "exec"), env
    )
    return env["rasterization"]


def main(args):
    args.out.mkdir(exist_ok=True, parents=True)
    if not args.profile and any(
        (args.out / name).exists() for name in ("anchor_e2e.csv", "anchor_parity.csv")
    ):
        raise FileExistsError(f"Choose a fresh timing directory: {args.out}")
    folder = probe.ROOT / "model" / args.scene
    eng = probe.Engine(folder / "point_cloud/iteration_30000/point_cloud.ply")
    cam = probe.poses(
        json.loads((folder / "cameras.json").read_text()),
        [0, 3, 6, 9, 12],
        24,
        args.width,
    )[0]
    modes = ("packed", "indexed", "materialized")
    fns = {m: build(m, args.profile) for m in modes}

    def draw(m):
        return fns[m](
            eng.xyz,
            eng.quat,
            eng.scale,
            eng.op,
            eng.sh,
            cam["V"],
            cam["K"],
            cam["w"],
            cam["h"],
            near_plane=0.01,
            far_plane=100.0,
            sh_degree=3,
            packed=True,
        )

    for m in modes:
        for _ in range(5 if args.profile else 12):
            draw(m)
    torch.cuda.synchronize()
    if args.profile:
        torch.cuda.cudart().cudaProfilerStart()
        for rep in range(5):
            for m in modes:
                with torch.cuda.nvtx.range(f"mode/{m}/{rep}"):
                    draw(m)
                    torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
        return
    ref = draw("packed")
    for m in modes:
        out = draw(m)
        diff = (out[0] - ref[0]).abs().max().item()
        assert diff <= 1e-4
        for key in (
            "gaussian_ids",
            "isect_ids",
            "flatten_ids",
            "tiles_per_gauss",
            "isect_offsets",
        ):
            assert torch.equal(out[2][key], ref[2][key]), key
        probe.write_row(
            args.out / "anchor_parity.csv",
            dict(
                mode=m,
                rgb_max=diff,
                pairs=ref[2]["isect_ids"].numel(),
                projected=ref[2]["gaussian_ids"].numel(),
            ),
        )
        del out
    del ref
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    rng = random.Random(467)
    for rep in range(30):
        order = list(modes)
        rng.shuffle(order)
        for mode in order:
            start.record()
            out = draw(mode)
            end.record()
            end.synchronize()
            elapsed = start.elapsed_time(end)
            del out
            probe.write_row(
                args.out / "anchor_e2e.csv", dict(rep=rep, mode=mode, gpu_ms=elapsed)
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--scene", required=True)
    p.add_argument("--width", type=int, required=True)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--profile", action="store_true")
    with torch.inference_mode():
        main(p.parse_args())
