$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
while (-not (Test-Path -LiteralPath 'tmp/gpu-wheels/READY.json')) {
    Start-Sleep -Seconds 5
}
wsl -d Ubuntu -- bash /mnt/e/projects/BCI/scripts/setup_gpu_wsl.sh
if ($LASTEXITCODE -ne 0) { throw 'GPU environment verification failed.' }
# A01 fusion is already training on Windows. Work on the other subjects first
# so that two processes never write the same checkpoint directory.
wsl -d Ubuntu -- bash /mnt/e/projects/BCI/scripts/train_gpu_wsl.sh --subjects 2 3 4 5 6 7 8 9 1 --variants fusion temporal wavelet --epochs 200 --evaluate
if ($LASTEXITCODE -ne 0) { throw 'GPU training or evaluation failed.' }
& '.venv/Scripts/python.exe' scripts/report_fusion.py
if ($LASTEXITCODE -ne 0) { throw 'Training report generation failed.' }
