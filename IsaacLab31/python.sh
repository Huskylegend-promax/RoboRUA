#!/usr/bin/env bash
set -euo pipefail
runtime="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
unset PYTHONPATH PYTHONHOME CONDA_PREFIX CONDA_DEFAULT_ENV ISAAC_PATH CARB_APP_PATH EXP_PATH LD_PRELOAD
export VIRTUAL_ENV="$runtime/.venv"
export CUDA_HOME="$VIRTUAL_ENV/lib/python3.12/site-packages/nvidia/cu13"
export PATH="$VIRTUAL_ENV/bin:$CUDA_HOME/bin:/usr/local/bin:/usr/bin:/bin"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export XDG_CACHE_HOME="$runtime/cache" XDG_CONFIG_HOME="$runtime/config" XDG_DATA_HOME="$runtime/data"
export TMPDIR="$runtime/cache/tmp"
mkdir -p "$TMPDIR"
export WARP_CACHE_PATH="$runtime/cache/warp" CUDA_CACHE_PATH="$runtime/cache/cuda"
export TORCH_HOME="$runtime/cache/torch" HF_HOME="$runtime/cache/huggingface"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=4 MKL_NUM_THREADS=2
# Same Kit 6.3 launch setting as the existing local RoboRUA simulator.
export OMNI_KIT_ACCEPT_EULA="${OMNI_KIT_ACCEPT_EULA:-YES}"
exec "$VIRTUAL_ENV/bin/python" "$@"
