"""Repeat Round-2 timing/quality and separately measure clean, model-inclusive allocation."""

import argparse
import json
from pathlib import Path
import torch

import probe
from clip_followup import render

MODES = ("packed", "dense", "indexed", "clip", "clip_indexed")


def memory_and_parity(args):
    source = probe.ROOT / "model" / args.scene
    eng = probe.Engine(source / "point_cloud/iteration_30000/point_cloud.ply")
    cams = probe.poses(
        json.loads((source / "cameras.json").read_text()),
        [0, 3, 6, 9, 12],
        24,
        args.width,
    )
    dest = Path(args.out)
    for mode in MODES:
        for cam in cams[:12]:
            eng.gs(cam, mode)
        torch.cuda.synchronize()
        for cam in cams:
            base = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            out = eng.gs(cam, mode)
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated()
            del out
            assert torch.cuda.memory_allocated() == base
            probe.write_row(
                dest / "memory.csv",
                dict(
                    mode=mode,
                    frame=cam["frame"],
                    base_bytes=base,
                    peak_bytes=peak,
                    temp_bytes=peak - base,
                ),
            )
    for cam in cams:
        a = eng.gs(cam, "clip")
        b = eng.gs(cam, "clip_indexed")
        diff = (a[0] - b[0]).abs()
        assert torch.isfinite(diff).all() and eng.counts(a, "clip") == eng.counts(
            b, "clip_indexed"
        )
        probe.write_row(
            dest / "parity.csv",
            dict(frame=cam["frame"], max_abs=diff.max().item(), mae=diff.mean().item()),
        )
        del a, b, diff


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--scene", required=True)
    p.add_argument("--width", type=int, required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(
        modes=",".join(MODES),
        anchors="0,3,6,9,12",
        steps=24,
        sample=12,
        warm=12,
        reps=3,
        seed=467,
        counters=False,
    )
    a = p.parse_args()
    probe.Engine.gs = render
    with torch.inference_mode():
        probe.main(a)
        memory_and_parity(a)
    print("CLOSURE_VALIDATED", flush=True)
