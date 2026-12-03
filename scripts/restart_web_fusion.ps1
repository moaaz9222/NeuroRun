$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
$taskStatus = Get-Content -LiteralPath 'artifacts/models/fusion_v2/job_status.json' -Raw | ConvertFrom-Json
if ($taskStatus.state -ne 'complete') { throw 'Wait for frozen training and E evaluation to complete.' }
$taskConnection = Get-NetTCPConnection -LocalPort 8501 -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
if ($taskConnection) {
    $taskOwner = [int]$taskConnection.OwningProcess
    $taskProcess = Get-CimInstance Win32_Process -Filter "ProcessId = $taskOwner"
    if ($taskProcess.CommandLine -notmatch '-m\s+neurorun\.web(?:\s|$)') {
        throw 'Port 8501 belongs to another application; refusing to stop it.'
    }
    Write-Output "Restarting the existing NeuroRun server (PID $taskOwner)."
    Stop-Process -Id $taskOwner -Force
    Start-Sleep -Milliseconds 500
}
& '.venv/Scripts/python.exe' -m neurorun.web
