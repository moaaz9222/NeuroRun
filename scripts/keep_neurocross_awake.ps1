param(
    [Parameter(Mandatory = $true)]
    [int]$TrainingProcessId
)

$ErrorActionPreference = 'Stop'
$neuroReports = Join-Path (Split-Path -Parent $PSScriptRoot) 'reports\neurocross_mi'
$neuroStateFile = Join-Path $neuroReports 'awake_guard.json'
$neuroMutex = [System.Threading.Mutex]::new($false, 'Local\NeuroRunCampaignAwake')
$neuroOwnsMutex = $false
$neuroRequested = $false

try {
    $neuroOwnsMutex = $neuroMutex.WaitOne(0)
    if (-not $neuroOwnsMutex) { exit 0 }
    $neuroTraining = Get-Process -Id $TrainingProcessId
    $neuroStartTicks = $neuroTraining.StartTime.Ticks
    Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
public static class NeuroRunPower {
    [DllImport("kernel32.dll")]
    public static extern uint SetThreadExecutionState(uint flags);
}
'@
    # Keep the system awake while allowing the display to switch off normally.
    if ([NeuroRunPower]::SetThreadExecutionState([uint32]2147483649) -eq 0) {
        throw 'Windows rejected the temporary system-awake request.'
    }
    $neuroRequested = $true
    @{
        active = $true
        guard_pid = $PID
        training_pid = $TrainingProcessId
        started_utc = [DateTime]::UtcNow.ToString('o')
    } | ConvertTo-Json | Set-Content -LiteralPath $neuroStateFile
    while ($true) {
        $neuroCurrent = Get-Process -Id $TrainingProcessId -ErrorAction SilentlyContinue
        if (-not $neuroCurrent -or $neuroCurrent.StartTime.Ticks -ne $neuroStartTicks) { break }
        Start-Sleep -Seconds 30
    }
}
finally {
    if ($neuroRequested) {
        [void][NeuroRunPower]::SetThreadExecutionState([uint32]2147483648)
        @{
            active = $false
            guard_pid = $PID
            training_pid = $TrainingProcessId
            ended_utc = [DateTime]::UtcNow.ToString('o')
        } | ConvertTo-Json | Set-Content -LiteralPath $neuroStateFile
    }
    if ($neuroOwnsMutex) { $neuroMutex.ReleaseMutex() }
    $neuroMutex.Dispose()
}
