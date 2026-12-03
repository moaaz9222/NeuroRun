#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src"
export TF_CPP_MIN_LOG_LEVEL=2
task_native_root="$(python3 -c 'from pathlib import Path; print(Path.home()/".local/share/neurorun-gpu")')"
mkdir -p "$task_native_root/wheels"
echo "Native Linux GPU environment: $task_native_root/venv"
for task_wheel in "$PWD"/tmp/gpu-wheels/*.whl; do
  task_name="$(basename "$task_wheel")"
  if [[ ! -f "$task_native_root/wheels/$task_name" ]]; then
    cp "$task_wheel" "$task_native_root/wheels/$task_name"
  fi
done
python3 -m venv --without-pip "$task_native_root/venv"
if ! "$task_native_root/venv/bin/python" -m pip --version >/dev/null 2>&1; then
  "$task_native_root/venv/bin/python" scripts/bootstrap_gpu_pip.py
fi
"$task_native_root/venv/bin/python" -m pip install --no-compile --no-index \
  --find-links "$task_native_root/wheels" -r requirements-gpu-wsl.txt
env -u PYTHONPATH "$task_native_root/venv/bin/python" -m pip check
env -u PYTHONPATH "$task_native_root/venv/bin/python" -m pip freeze > requirements-gpu-lock.txt
mkdir -p reports/fusion
printf '%s\n' "$task_native_root/venv/bin/python" > reports/fusion/gpu_runtime_path.txt
source scripts/gpu_environment.sh
"$task_native_root/venv/bin/python" scripts/check_gpu.py
