"""Separate trace and image parity replays. Use --parity for the full matched trajectory."""

import argparse
import json
import torch
import confirm
import probe


def execute(args):
    if args.parity:
        args.parity.parent.mkdir(parents=True, exist_ok=True)
        if args.parity.exists():
            raise FileExistsError(args.parity)
    folder = probe.ROOT / "model" / args.scene
    engine = probe.Engine(folder / "point_cloud/iteration_30000/point_cloud.ply")
    engine.dc = engine.sh[:, :1, :].contiguous()
    route = probe.poses(
        json.loads((folder / "cameras.json").read_text()),
        [0, 3, 6, 9, 12],
        24,
        args.width,
    )
    if args.parity:
        for cam in route:
            reference = engine.gs(cam, "packed")
            index = engine.gs(cam, "indexed")
            ra, rp, _ = engine.counts(reference, "packed")
            ia, ip, _ = engine.counts(index, "indexed")
            delta = (reference[0] - index[0]).abs()
            peak = delta.max().item()
            probe.write_row(
                args.parity,
                dict(
                    frame=cam["frame"],
                    width=cam["w"],
                    height=cam["h"],
                    active=ia,
                    pairs=ip,
                    ref_active=ra,
                    ref_pairs=rp,
                    max_abs=peak,
                    mae=delta.mean().item(),
                    meets_gate=peak <= 1e-4,
                ),
            )
            assert (ia, ip) == (ra, rp) and torch.isfinite(delta).all()
        return
    modes = ["packed", "indexed", "dense", "dc_pad", "dc_thin", "clip"]
    cam = route[0]
    for mode in modes:
        for _ in range(5):
            engine.gs(cam, mode)
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    for rep in range(5):
        for mode in modes:
            torch.cuda.nvtx.range_push(f"{mode}/{rep}")
            engine.gs(cam, mode)
            torch.cuda.synchronize()
            torch.cuda.nvtx.range_pop()
    torch.cuda.cudart().cudaProfilerStop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", default="truck")
    parser.add_argument("--width", type=int, default=800)
    parser.add_argument("--parity", type=probe.Path)
    probe.Engine.gs = confirm.gs
    with torch.inference_mode():
        execute(parser.parse_args())
