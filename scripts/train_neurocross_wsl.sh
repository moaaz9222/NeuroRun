#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src"
export TF_CPP_MIN_LOG_LEVEL=2
export CUDA_VISIBLE_DEVICES=0
source scripts/gpu_environment.sh
mkdir -p reports/neurocross_mi
# Linux flock prevents duplicate writers and competing GPU jobs for this campaign.
exec 9>reports/neurocross_mi/worker.lock
flock -n 9 || { echo "A NeuroRun-MI worker is already active"; exit 1; }
"$neurorun_gpu_env/bin/python" -u scripts/train_neurocross.py --require-gpu "$@" 2>&1 | tee -a reports/neurocross_mi/training.log
