$ErrorActionPreference = 'Stop'
$neuroWorkspace = Split-Path -Parent $PSScriptRoot
$neuroReports = Join-Path $neuroWorkspace 'reports\neurocross_mi'
New-Item -ItemType Directory -Path $neuroReports -Force | Out-Null
# The Linux worker also owns flock, so repeated launches cannot duplicate training.
$neuroProcess = Start-Process -FilePath 'wsl.exe' `
    -ArgumentList @('-d', 'Ubuntu', '--', 'bash', 'scripts/run_neurocross_campaign.sh') `
    -WorkingDirectory $neuroWorkspace -WindowStyle Hidden -PassThru `
    -RedirectStandardOutput (Join-Path $neuroReports 'launcher.stdout.log') `
    -RedirectStandardError (Join-Path $neuroReports 'launcher.stderr.log')
$neuroProcess.Id | Set-Content -LiteralPath (Join-Path $neuroReports 'launcher.pid')
Write-Output "Started NeuroRun-MI campaign launcher PID $($neuroProcess.Id)"
