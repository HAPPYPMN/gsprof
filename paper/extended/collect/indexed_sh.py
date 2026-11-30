"""Forward-only, single-view SH3 ablation for gsplat 1.5.3, outside the installed package."""

import inspect
import torch
import triton
import triton.language as tl
import gsplat.rendering as rendering


@triton.jit
def _indexed_sh(
    X, C, I, R, CAM, OUT, count, cam_stride: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    band = tl.arange(0, 16)
    ch = tl.arange(0, 4)
    valid = row < count
    idx = tl.load(I + row, valid, 0).to(tl.int64)
    x = tl.load(X + 3 * idx, valid, 0) - tl.load(CAM)
    y = tl.load(X + 3 * idx + 1, valid, 0) - tl.load(CAM + cam_stride)
    z = tl.load(X + 3 * idx + 2, valid, 0) - tl.load(CAM + 2 * cam_stride)
    norm = tl.rsqrt(x * x + y * y + z * z)
    x = x * norm
    y = y * norm
    z = z * norm
    a = band[None, :]
    Xb = x[:, None]
    Yb = y[:, None]
    Zb = z[:, None]
    xy = 2 * Xb * Yb
    xx = Xb * Xb - Yb * Yb
    zz = Zb * Zb
    b = tl.full((BLOCK, 16), 0.2820947917738781, tl.float32)
    b = tl.where(a == 1, -0.48860251190292 * Yb, b)
    b = tl.where(a == 2, 0.48860251190292 * Zb, b)
    b = tl.where(a == 3, -0.48860251190292 * Xb, b)
    b = tl.where(a == 4, 0.5462742152960395 * xy, b)
    b = tl.where(a == 5, -1.092548430592079 * Zb * Yb, b)
    b = tl.where(a == 6, 0.9461746957575601 * zz - 0.3153915652525201, b)
    b = tl.where(a == 7, -1.092548430592079 * Zb * Xb, b)
    b = tl.where(a == 8, 0.5462742152960395 * xx, b)
    b = tl.where(a == 9, -0.5900435899266435 * (Xb * xy + Yb * xx), b)
    b = tl.where(a == 10, 1.445305721320277 * Zb * xy, b)
    b = tl.where(a == 11, (-2.285228997322329 * zz + 0.4570457994644658) * Yb, b)
    b = tl.where(a == 12, Zb * (1.865881662950577 * zz - 1.119528997770346), b)
    b = tl.where(a == 13, (-2.285228997322329 * zz + 0.4570457994644658) * Xb, b)
    b = tl.where(a == 14, 1.445305721320277 * Zb * xx, b)
    b = tl.where(a == 15, -0.5900435899266435 * (Xb * xx - Yb * xy), b)
    offsets = idx[:, None, None] * 48 + band[None, :, None] * 3 + ch[None, None, :]
    coef = tl.load(C + offsets, valid[:, None, None] & (ch[None, None, :] < 3), 0)
    rgb = tl.sum(coef * b[:, :, None], axis=1)
    active = (tl.load(R + 2 * row, valid, 0) > 0) & (
        tl.load(R + 2 * row + 1, valid, 0) > 0
    )
    tl.store(
        OUT + 3 * row[:, None] + ch[None, :],
        tl.where(active[:, None], rgb, 0.0),
        valid[:, None] & (ch[None, :] < 3),
    )


def indexed(means, colors, ids, radii, campos):
    assert (
        means.is_contiguous() and colors.is_contiguous() and colors.shape[1:] == (16, 3)
    )
    assert (
        campos.numel() == 3
        and radii.is_contiguous()
        and radii.shape == (ids.numel(), 2)
    )
    out = torch.empty((ids.numel(), 3), device=means.device, dtype=means.dtype)
    if ids.numel():
        _indexed_sh[(triton.cdiv(ids.numel(), 16),)](
            means,
            colors,
            ids,
            radii,
            campos,
            out,
            ids.numel(),
            campos.stride(-1),
            16,
            num_warps=4,
        )
    return out


def make_variant():
    src = inspect.getsource(rendering.rasterization)
    start = src.index("            dirs = (", src.index("# Colors are SH coefficients"))
    end = src.index("        else:\n            dirs = means[", start)
    block = src[start:end]
    assert (
        "colors.view(B, N, -1, 3)[batch_ids, gaussian_ids]" in block
        and "colors = spherical_harmonics" in block
    )
    src = (
        src[:start]
        + "            assert sh_degree == 3 and B == C == 1\n            colors = indexed(means, colors, gaussian_ids, radii, campos)\n"
        + src[end:]
    )
    namespace = dict(rendering.__dict__, indexed=indexed)
    exec(compile(src, "<isolated indexed SH3>", "exec"), namespace)
    return namespace["rasterization"]
