# Collect a new run on a GPU

Use the [CPU quick start](README.md) to reproduce the published numbers from archived records. The following Linux commands run the actual measurements. Fresh timings depend on GPU clocks, load and software versions.

## Set up the rendering environment

Use a CUDA-enabled environment with PyTorch 2.6.0+cu118, gsplat 1.5.3, its matching Triton, NumPy, SciPy, Pillow, plyfile and lpips (AlexNet). Allow the LPIPS dependencies to fetch their pretrained weights on first use or provision the Torch cache. Install GSProf in this environment. Build the bundled **tile-16 instrumented reference rasterizer** as described in [the reference collection instructions](../COLLECT.md). Put its build-lib directory on PYTHONPATH. The extended probes load the original Graphdeco SSIM implementation from the checkout.

Set `GSPROF_ASSETS` to the parent of the following directories and select a free GPU with `CUDA_VISIBLE_DEVICES`. The [input guide](../INPUTS.md) lists the checkpoint and image sources. Preserve the original camera JSON order.

```text
$GSPROF_ASSETS/
  model/truck/cameras.json
  model/truck/point_cloud/iteration_30000/point_cloud.ply
  data/truck/images/...
```

## Run one complete case

From the GSProf repository root, choose a fresh output tree:

```bash
C=paper/extended/collect
R=build/my-records
CASE="$R/cases/truck_800"
python "$C/measure.py" --scene truck --width 800 --out "$CASE"
python "$C/replay.py" --scene truck --width 800 --parity "$CASE/geometry.csv"
gsprof analyze --input "$R" --output build/my-results
```

This collects 97 poses × 3 sweeps × 5 modes, image-quality anchors, and independent allocator replays. To collect all eight configurations, use bicycle, bonsai, truck and drjohnson at widths 800 and 1920.

## SH3 materialization and stage attribution

Use Nsight Systems with CUDA and NVTX tracing. Keep normal timing and profiling in separate processes. Each host launch is matched to the enclosing NVTX ranges by its thread and launch timestamp.

```bash
T="$CASE/trace"
python "$C/trace.py" --scene truck --width 800 --out "$T"
nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx \
  --capture-range=cudaProfilerApi --capture-range-end=stop -o "$T/cuda" \
  python "$C/trace.py" --scene truck --width 800 --out "$T" --profile
nsys export --type sqlite -o "$T/cuda.sqlite" "$T/cuda.nsys-rep"
gsprof nsys-events --input "$T/cuda.sqlite" --output "$T/kernels.csv"
gsprof analyze --input "$R" --output build/my-results
```

The indexed and materialized paths specialize the packed, single-camera full-SH3 forward branch of gsplat **1.5.3** in memory. The standard packed path remains the control. The scripts check pixel and geometry parity before collecting the independent normal timings.

## Other experiments

```bash
python "$C/near_plane.py" --scene truck --out "$R/near_plane/truck.csv"
python "$C/confirm.py" --scene truck --width 800 --out "$CASE/earlier"
python "$C/codec_probe.py" --model "$COMPGS_4K" --out "$R/compgs/4k"
python "$C/codec_probe.py" --model "$COMPGS_32K" --out "$R/compgs/32k"
gsprof analyze --input "$R" --output build/my-results
```

The CompGS experiment uses the authors' two original Truck checkpoints, with the released 4k and 32k codebooks. Point each variable at the extracted directory containing `kmeans_args.npy`, `kmeans_inds.bin`, `kmeans_centers.pth`, `point_cloud.ply` and the matching `cameras.json`. The code verifies the three camera poses against the original Truck cameras. Use the unpruned checkpoints for the published comparison. [CompGS authors' models and instructions](https://github.com/UCDvision/compact3d)
