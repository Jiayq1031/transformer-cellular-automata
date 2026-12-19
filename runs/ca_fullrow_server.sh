#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HOME="$PWD/.cache/huggingface"
export XDG_CACHE_HOME="$PWD/.cache"
export NANOCHAT_BASE_DIR="$PWD/.cache/nanochat"
export TORCH_HOME="$PWD/.cache/torch"
export TRITON_CACHE_DIR="$PWD/.cache/triton"
export TORCHINDUCTOR_CACHE_DIR="$PWD/.cache/torchinductor"
export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1
PYTHON="${PYTHON:-python}"
mkdir -p artifacts/fullrow_baseline
"$PYTHON" -c 'from importlib.metadata import distributions; print("\n".join(sorted(d.name + "==" + d.version for d in distributions())))' > artifacts/fullrow_baseline/environment.txt
nvidia-smi > artifacts/fullrow_baseline/hardware.txt
tar -czf artifacts/fullrow_baseline/source.tar.gz ca nanochat scripts configs data/manifests tests runs pyproject.toml uv.lock
"$PYTHON" -u -m scripts.ca_fullrow_pipeline
