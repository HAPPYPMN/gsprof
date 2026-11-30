"""Validation entry. Uses the pilot timing and counter protocol and adds a paired temporal test."""

import argparse
import json
import sys
import torch

import probe
from indexed_sh import make_variant

original = probe.Engine.gs


def gs(self, c, mode):
    if mode != "indexed":
        return original(self, c, mode)
    if not hasattr(self, "indexed"):
        self.indexed = make_variant()
    return self.indexed(
        self.xyz,
        self.quat,
        self.scale,
        self.op,
        self.sh,
        c["V"],
        c["K"],
        c["w"],
        c["h"],
        near_plane=0.01,
        far_plane=100.0,
        sh_degree=3,
        packed=True,
        backgrounds=None,
    )


def paired(a):
    folder = probe.ROOT / "model" / a.scene
    eng = probe.Engine(folder / "point_cloud/iteration_30000/point_cloud.ply")
    eng.dc = eng.sh[:, :1, :].contiguous()
    route = probe.poses(
        json.loads((folder / "cameras.json").read_text()),
        [int(x) for x in a.anchors.split(",")],
        a.steps,
        a.width,
    )
    dest = probe.Path(a.out)
    modes = a.modes.split(",")
    for frame in range(0, len(route) - 1, a.sample):
        for m in modes:
            prev = None
            for k in [frame, frame + 1]:
                c = route[k]
                base = "dc_pad" if m in ("dc_pad", "dc_thin") else "packed"
                ref = eng.gs(c, base)
                target = eng.ref(c) if m == "graph" else eng.gs(c, m)
                refim = eng.image(ref, base)
                targetim = eng.image(target, m)
                diff = targetim - refim
                if not torch.isfinite(diff).all():
                    raise ValueError("non-finite residual")
                active, pairs, _ = eng.counts(target, m)
                ref_active, ref_pairs, _ = eng.counts(ref, base)
                if m in ("indexed", "dc_thin"):
                    assert ref_pairs == pairs and ref_active == active
                if m == "dc_thin":
                    assert torch.equal(targetim, refim)
                if k == frame:
                    prev = diff.clone()
                else:
                    probe.write_row(
                        dest / "temporal.csv",
                        dict(
                            frame0=frame,
                            frame1=k,
                            mode=m,
                            ref=base,
                            pairs=pairs,
                            ref_pairs=ref_pairs,
                            max_abs=diff.abs().max().item(),
                            mae=diff.abs().mean().item(),
                            residual_delta_mae=(diff - prev).abs().mean().item(),
                        ),
                    )
                del ref, target, refim, targetim, diff
    torch.cuda.synchronize()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--scene", required=True)
    p.add_argument("--width", required=True, type=int)
    p.add_argument("--out", required=True)
    p.add_argument("--modes", default="graph,packed,indexed,dense,clip,dc_pad,dc_thin")
    p.add_argument("--anchors", default="0,3,6,9,12")
    p.add_argument("--steps", type=int, default=24)
    p.add_argument("--sample", type=int, default=12)
    p.add_argument("--warm", type=int, default=12)
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--seed", type=int, default=467)
    p.set_defaults(counters=True)
    a = p.parse_args()
    probe.Engine.gs = gs
    with torch.inference_mode():
        probe.main(a)
        paired(a)
    print("VALIDATED", flush=True)
