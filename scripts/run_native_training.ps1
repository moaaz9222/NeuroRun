$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
wsl -d Ubuntu -- bash /mnt/e/projects/BCI/scripts/setup_native_gpu_wsl.sh
if ($LASTEXITCODE -ne 0) { throw 'Native GPU environment verification failed.' }
wsl -d Ubuntu -- bash /mnt/e/projects/BCI/scripts/train_gpu_wsl.sh --subjects 2 3 4 5 6 7 8 9 1 --variants fusion temporal wavelet --epochs 200 --evaluate
if ($LASTEXITCODE -ne 0) { throw 'GPU training or evaluation failed.' }
& '.venv/Scripts/python.exe' scripts/report_fusion.py
if ($LASTEXITCODE -ne 0) { throw 'Training report generation failed.' }

