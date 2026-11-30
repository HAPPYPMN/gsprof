"""Post-hoc diagnostic of between-backend RGB differences on the interpolated route."""

import argparse
import json
import torch
import probe

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--scene", required=True)
    p.add_argument("--out", type=probe.Path, required=True)
    a = p.parse_args()
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        if a.out.exists():
            raise FileExistsError(a.out)
    folder = probe.ROOT / "model" / a.scene
    with torch.inference_mode():
        eng = probe.Engine(folder / "point_cloud/iteration_30000/point_cloud.ply")
        cams = probe.poses(
            json.loads((folder / "cameras.json").read_text()), [0, 3, 6, 9, 12], 24, 800
        )
        for cam in cams[::12]:
            ref = eng.ref(cam)[1]
            for near in (0.01, 0.2):
                out = probe.rasterization(
                    eng.xyz,
                    eng.quat,
                    eng.scale,
                    eng.op,
                    eng.sh,
                    cam["V"],
                    cam["K"],
                    cam["w"],
                    cam["h"],
                    near_plane=near,
                    far_plane=100.0,
                    sh_degree=3,
                    packed=True,
                    tile_size=16,
                )
                diff = (eng.image(out, "packed") - ref).abs()
                assert torch.isfinite(diff).all()
                active, pairs, _ = eng.counts(out, "packed")
                probe.write_row(
                    a.out,
                    dict(
                        frame=cam["frame"],
                        photo=cam["photo"],
                        near=near,
                        graph_mae=diff.mean().item(),
                        graph_max=diff.max().item(),
                        n_active=active,
                        n_pair=pairs,
                    ),
                )
