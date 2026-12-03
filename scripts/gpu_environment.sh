#!/usr/bin/env bash
# Locate pip-installed CUDA libraries in this workspace's WSL environment.
neurorun_gpu_env="$PWD/.gpu-venv"
if [[ -f reports/fusion/gpu_runtime_path.txt ]]; then
  neurorun_gpu_env="$(dirname "$(dirname "$(cat reports/fusion/gpu_runtime_path.txt)")")"
fi
for neurorun_gpu_lib_dir in "$neurorun_gpu_env"/lib/python*/site-packages/nvidia/*/lib; do
  if [[ -d "$neurorun_gpu_lib_dir" ]]; then
    export LD_LIBRARY_PATH="$neurorun_gpu_lib_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  fi
done
for neurorun_gpu_bin_dir in "$neurorun_gpu_env"/lib/python*/site-packages/nvidia/*/bin; do
  if [[ -d "$neurorun_gpu_bin_dir" ]]; then
    export PATH="$neurorun_gpu_bin_dir:$PATH"
  fi
done
