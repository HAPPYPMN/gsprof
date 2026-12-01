"""Capture one uninstrumented Forward on a selected photo anchor after matched warmup."""

import json
import sys
from pathlib import Path

import torch
from anchor import build, probe


@torch.inference_mode()
def main(mode, scene="truck", width=800, frame=0):
    folder = probe.ROOT / "model" / scene
    engine = probe.Engine(folder / "point_cloud/iteration_30000/point_cloud.ply")
    cameras = json.loads((folder / "cameras.json").read_text())
    cam = probe.poses(cameras, [0, 3, 6, 9, 12], 24, int(width))[int(frame)]

    def draw(fn):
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
            sh_degree=3,
            packed=True,
        )

    fn = build(mode, False)
    ref = draw(build("packed", False))
    trial = draw(fn)
    diff = float((ref[0] - trial[0]).abs().max())
    assert diff <= 1e-4
    for key in (
        "gaussian_ids",
        "isect_ids",
        "flatten_ids",
        "tiles_per_gauss",
        "isect_offsets",
    ):
        assert torch.equal(ref[2][key], trial[2][key])
    print(
        "ANCHOR",
        json.dumps(
            dict(
                mode=mode,
                max_abs=diff,
                frame=int(frame),
                photo=cam["photo"],
                width=cam["w"],
                height=cam["h"],
                projected=ref[2]["gaussian_ids"].numel(),
                pairs=ref[2]["isect_ids"].numel(),
            )
        ),
        file=sys.stderr,
        flush=True,
    )
    del ref, trial
    for _ in range(12):
        draw(fn)
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    out = draw(fn)
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()
    del out


if __name__ == "__main__":
    main(*sys.argv[1:])
