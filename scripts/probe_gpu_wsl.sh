#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src"
export TF_CPP_MIN_LOG_LEVEL=2
source scripts/gpu_environment.sh
"$neurorun_gpu_env/bin/python" scripts/check_gpu.py
