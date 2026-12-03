#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PIP_CACHE_DIR="$PWD/tmp/pip-gpu-cache"
.gpu-venv/bin/python -m pip install --dry-run --ignore-installed --only-binary=:all: \
  --report tmp/gpu_install_plan.json -r requirements-gpu-wsl.txt

