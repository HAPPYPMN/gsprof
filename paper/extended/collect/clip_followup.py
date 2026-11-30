"""Post-hoc check of composability at the resolution reversal on DrJohnson."""

import argparse
import torch
import confirm
import probe


def render(self, cam, mode):
    if mode != "clip_indexed":
        return confirm.gs(self, cam, mode)
    if not hasattr(self, "indexed"):
        self.indexed = confirm.make_variant()
    return self.indexed(
        self.xyz,
        self.quat,
        self.scale,
        self.op,
        self.sh,
        cam["V"],
        cam["K"],
        cam["w"],
        cam["h"],
        near_plane=0.01,
        far_plane=100.0,
        sh_degree=3,
        packed=True,
        radius_clip=2.0,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--width", required=True, type=int)
    p.add_argument("--out", required=True)
    p.set_defaults(
        scene="drjohnson",
        modes="packed,indexed,clip,clip_indexed",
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
        folder = probe.ROOT / "model" / a.scene
        engine = probe.Engine(folder / "point_cloud/iteration_30000/point_cloud.ply")
        route = probe.poses(
            probe.json.loads((folder / "cameras.json").read_text()),
            [0, 3, 6, 9, 12],
            24,
            a.width,
        )
        for cam in route:
            direct = engine.gs(cam, "clip_indexed")
            source = engine.gs(cam, "clip")
            diff = (direct[0] - source[0]).abs()
            assert torch.isfinite(diff).all() and engine.counts(
                direct, "clip_indexed"
            ) == engine.counts(source, "clip")
            probe.write_row(
                probe.Path(a.out) / "parity.csv",
                dict(
                    frame=cam["frame"],
                    max_abs=diff.max().item(),
                    mae=diff.mean().item(),
                    pairs=engine.counts(direct, "clip_indexed")[1],
                ),
            )
    print("FOLLOWUP_VALIDATED", flush=True)
