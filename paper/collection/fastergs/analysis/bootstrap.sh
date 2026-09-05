#!/usr/bin/env bash
set -euo pipefail
root=/data/peiminnan/gsprof-new-baselines-20260905/fastergs
python=/data/peiminnan/anaconda3/envs/gaussian_splatting/bin/python
mkdir -p "$root/logs" "$root/results" "$root/scripts"
export CUDA_VISIBLE_DEVICES=0
export CUDA_HOME=/data/peiminnan/cuda-11.8
export PATH="$CUDA_HOME/bin:$(dirname "$python"):$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export TORCH_CUDA_ARCH_LIST=8.6
export MAX_JOBS=4
"$python" -m venv --system-site-packages "$root/venv"
cd "$root/upload/source/FasterGSTestbedCudaBackend"
"$root/venv/bin/python" -m pip install --no-build-isolation --no-deps . > "$root/logs/build.log" 2>&1
"$root/venv/bin/python" -c 'import torch; from FasterGSTestbedCudaBackend import _C; print(torch.__version__, _C.__file__)'
