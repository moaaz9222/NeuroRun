#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PIP_CACHE_DIR="$PWD/tmp/pip-gpu-cache"
export PYTHONPATH="$PWD/src"
export TF_CPP_MIN_LOG_LEVEL=2
python3 -m venv --without-pip .gpu-venv
if ! .gpu-venv/bin/python -m pip --version >/dev/null 2>&1; then
  .gpu-venv/bin/python scripts/bootstrap_gpu_pip.py
fi
if [[ -f tmp/gpu-wheels/READY.json ]]; then
  .gpu-venv/bin/python -m pip install --no-index --find-links tmp/gpu-wheels -r requirements-gpu-wsl.txt
else
  .gpu-venv/bin/python -m pip install --timeout 90 --retries 8 -r requirements-gpu-wsl.txt
fi
.gpu-venv/bin/python -m pip freeze > requirements-gpu-lock.txt
source scripts/gpu_environment.sh
.gpu-venv/bin/python scripts/check_gpu.py
