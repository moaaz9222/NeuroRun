#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src"
export TF_CPP_MIN_LOG_LEVEL=2
export CUDA_VISIBLE_DEVICES=0
source scripts/gpu_environment.sh
mkdir -p reports/fusion
"$neurorun_gpu_env/bin/python" scripts/train_fusion.py --require-gpu "$@" 2>&1 | tee -a reports/fusion/training.log
