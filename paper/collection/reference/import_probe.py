import diff_gaussian_rasterization as rasterizer

print(f"module={rasterizer.__file__}")
print(
    "instrumented_api="
    f"{hasattr(rasterizer._C, 'rasterize_gaussians_instrumented')}"
)
