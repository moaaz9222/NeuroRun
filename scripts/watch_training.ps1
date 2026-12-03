$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
while ($true) {
    $taskStatus = Get-Content -LiteralPath 'artifacts/models/fusion_v2/job_status.json' -Raw | ConvertFrom-Json
    $taskCompleteCount = @(Get-ChildItem -LiteralPath 'artifacts/models/fusion_v2' -Filter 'fusion_A??_*.json').Count
    $taskPrefix = 'artifacts/models/fusion_v2/training/fusion_A{0:00}_{1}' -f $taskStatus.current_subject, $taskStatus.current_variant
    $taskPhase = 'selection'
    if (Test-Path -LiteralPath ($taskPrefix + '/refit/progress.json')) { $taskPhase = 'refit' }
    $taskProgressPath = $taskPrefix + '/' + $taskPhase + '/progress.json'
    $taskEpoch = 0
    if (Test-Path -LiteralPath $taskProgressPath) {
        $taskEpoch = (Get-Content -LiteralPath $taskProgressPath -Raw | ConvertFrom-Json).epoch
    }
    Write-Output ('{0:HH:mm:ss}: {1}/27 saved; {2}; A{3:00} {4}; {5} epoch {6}' -f (Get-Date), $taskCompleteCount, $taskStatus.state, $taskStatus.current_subject, $taskStatus.current_variant, $taskPhase, $taskEpoch)
    if ($taskStatus.state -eq 'complete') { break }
    if ($taskStatus.state -eq 'interrupted') { throw $taskStatus.error }
    Start-Sleep -Seconds 20
}
& '.venv/Scripts/python.exe' scripts/verify_fusion_release.py
if ($LASTEXITCODE -ne 0) { throw 'Frozen result verification failed.' }
& '.venv/Scripts/python.exe' scripts/verify_fusion_replay.py --subjects 1 2 3 4 5 6 7 8 9 --session E
if ($LASTEXITCODE -ne 0) { throw 'Final replay verification failed.' }
