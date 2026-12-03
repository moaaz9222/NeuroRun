$ErrorActionPreference = 'Stop'
$neuroWorkspace = Split-Path -Parent $PSScriptRoot
$neuroReports = Join-Path $neuroWorkspace 'reports\neurocross_mi'
$neuroCompletion = Get-Content -LiteralPath (Join-Path $neuroWorkspace 'artifacts\experiments\neurocross_mi\run_v1\completion.json') -Raw | ConvertFrom-Json
$neuroRegistry = Get-Content -LiteralPath (Join-Path $neuroReports 'registry.json') -Raw | ConvertFrom-Json
if ($neuroCompletion.state -ne 'evaluated' -or $neuroRegistry.bundles.Count -ne 9 -or $neuroRegistry.evaluation_sha256 -ne $neuroCompletion.evaluation_sha256) {
    throw 'The complete evaluated release must be published before starting its application.'
}
$neuroConnection = Get-NetTCPConnection -LocalPort 8501 -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
if ($neuroConnection) {
    $neuroOwner = [int]$neuroConnection.OwningProcess
    $neuroExisting = Get-CimInstance Win32_Process -Filter "ProcessId = $neuroOwner"
    if ($neuroExisting.CommandLine -notmatch '-m\s+neurorun\.web(?:\s|$)') {
        throw 'Port 8501 belongs to another application.'
    }
    Write-Output "Existing NeuroRun server PID $neuroOwner is available; no duplicate started."
    exit 0
}
$neuroServer = Start-Process -FilePath (Join-Path $neuroWorkspace '.venv\Scripts\python.exe') `
    -ArgumentList @('-m', 'neurorun.web') -WorkingDirectory $neuroWorkspace -WindowStyle Hidden -PassThru `
    -RedirectStandardOutput (Join-Path $neuroReports 'web.stdout.log') `
    -RedirectStandardError (Join-Path $neuroReports 'web.stderr.log')
$neuroServer.Id | Set-Content -LiteralPath (Join-Path $neuroReports 'web.pid')
Write-Output "Started NeuroRun server PID $($neuroServer.Id) at http://127.0.0.1:8501"
