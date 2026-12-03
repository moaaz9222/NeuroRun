#!/usr/bin/env bash
set -euo pipefail
task_command="$(ps -p 419 -o args= || true)"
if [[ "$task_command" == '.gpu-venv/bin/python -m pip install --no-index'* ]]; then
  kill -TERM 419
fi
