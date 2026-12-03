#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src"
export TF_CPP_MIN_LOG_LEVEL=3
export CUDA_VISIBLE_DEVICES=0
source scripts/gpu_environment.sh
mkdir -p reports/neurocross_mi
exec 9>reports/neurocross_mi/worker.lock
flock -n 9 || { echo "A NeuroRun-MI worker is already active"; exit 1; }
experiment="${1:-artifacts/experiments/neurocross_mi/run_v1}"
{
  "$neurorun_gpu_env/bin/python" -u scripts/train_neurocross.py --require-gpu --stage campaign --output "$experiment"
  "$neurorun_gpu_env/bin/python" -u scripts/evaluate_neurocross.py --release "$experiment/release" --publish
  "$neurorun_gpu_env/bin/python" -u scripts/report_neurocross.py --experiment "$experiment"
} 2>&1 | tee -a reports/neurocross_mi/training.log
