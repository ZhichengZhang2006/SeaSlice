# Start the validation pilot only if the current local evidence queue finishes normally.
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$live = 'outputs/evidence_suite/live.json'
$state = Get-Content -Raw -LiteralPath $live | ConvertFrom-Json
if ($state.status -ne 'running') { throw 'No active evidence queue' }
$worker = Get-Process -Id $state.pid
if ($worker.ProcessName -ne 'python') { throw 'Unexpected evidence worker' }
$Host.UI.RawUI.WindowTitle = 'SeaSlice v18 | Waiting for evidence queue'
Write-Host "Waiting for evidence queue PID $($worker.Id). No GPU allocated. Close this window to cancel the handoff."
$worker.WaitForExit()
$final = Get-Content -Raw -LiteralPath $live | ConvertFrom-Json
if ($final.pid -ne $state.pid -or $final.started -ne $state.started -or
    $final.status -ne 'finished' -or $final.step -ne $final.total -or
    $final.detail -ne 'Supplementary experiments complete' -or
    (Test-Path -LiteralPath 'outputs/evidence_suite/STOP_AFTER_JOB') -or
    (Test-Path -LiteralPath 'outputs/v18_suite/STOP_AFTER_JOB')) {
    throw 'Evidence queue changed, stopped or failed. Pilot not started.'
}
& ./outputs/launch_v16_all5.ps1 -Suite v18
