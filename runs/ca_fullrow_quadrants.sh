#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HOME="$PWD/.cache/huggingface"
export XDG_CACHE_HOME="$PWD/.cache"
export NANOCHAT_BASE_DIR="$PWD/.cache/nanochat"
export TORCH_HOME="$PWD/.cache/torch"
export TRITON_CACHE_DIR="$PWD/.cache/triton"
export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1
"${PYTHON:-python}" -u -m scripts.ca_fullrow_quadrants "$@"
