#!/usr/bin/env python3
"""Direct Graphdeco official forward adapter exposing num_rendered."""

from __future__ import annotations

import os

from common_legacy import (
    base_manifest,
    canonical_gt,
    finalize,
    make_parser,
    measure_repeats,
    quality,
    save_ppm,
    setup,
    view_summary,
)
from graphdeco_direct_legacy import inputs, load_scene


ROOT_COMMIT = "2eee0e26d2d5fd00ec462df47752223952f6bf4e"
EXTENSION_COMMIT = "59f5f77e3ddbac3ed9db93ec2cfe99ed6c5d121d"


def main() -> None:
    args = setup(make_parser("Graphdeco official").parse_args())
    repo = os.environ["GRAPHDECO_REPO"]
    gaussians, cameras = load_scene(args.source, args.model, args.iteration, args.resolution, repo)
    from diff_gaussian_rasterization import _C

    raw_rows = []
    view_rows = []
    for view_index in args.view_ids:
        view = cameras[view_index]
        data = inputs(view, gaussians)

        def once():
            return _C.rasterize_gaussians(
                data["bg"], data["means"], data["colors"], data["opacity"],
                data["scales"], data["rot"], 1.0, data["cov"], data["view"],
                data["proj"], data["tanx"], data["tany"], data["h"], data["w"],
                data["sh"], data["degree"], data["cam"], False, False,
            )

        def extract(output):
            return {
                "image": output[1],
                "gaussian_count": int(gaussians.get_xyz.shape[0]),
                "active_count": int((output[2] > 0).sum()),
                "pair_count": int(output[0]),
            }

        raw, payload, memory = measure_repeats(
            once, extract, args.warmup, args.repeats, args.backend,
            view_index, view.image_name,
        )
        gt = canonical_gt(args.source, view.image_name, args.resolution, args.height)
        metrics = quality(payload["image"], gt)
        save_ppm(payload["image"], args.output / "images" / f"{view_index:02d}.ppm")
        raw_rows.extend(raw)
        view_rows.append(view_summary(raw, payload, memory, metrics))

    manifest = base_manifest(
        args,
        ROOT_COMMIT,
        EXTENSION_COMMIT,
        {
            "active_count": "count(radii > 0) from official preprocess output",
            "pair_count": "C++ num_rendered = final prefix-sum length before official radix sort",
            "gpu_ms": "outer CUDA-event time around direct official _C forward call",
        },
    )
    manifest["simple_knn_commit"] = "44f764299fa305faf6ec5ebd99939e0508331503"
    finalize(args, manifest, raw_rows, view_rows)


if __name__ == "__main__":
    main()
