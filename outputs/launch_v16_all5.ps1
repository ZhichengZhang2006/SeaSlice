[CmdletBinding()]
param([switch]$MonitorOnly, [ValidateSet('v16','v17','v18','evidence')][string]$Suite='v16')
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $root
$python = 'D:\Anaconda\envs\mmcv\python.exe'
$folder = Join-Path $PSScriptRoot "${Suite}_suite"
New-Item -ItemType Directory -Path $folder -Force | Out-Null
$live = Join-Path $folder 'live.json'
$Host.UI.RawUI.WindowTitle = "SeaSlice $Suite  |  Local CUDA 0"
function Read-SeaSliceJson([string]$Path) {
    try { return (Get-Content -LiteralPath $Path -Raw -Encoding UTF8 -ErrorAction Stop | ConvertFrom-Json) }
    catch { return $null }
}
function Test-SeaSliceWorker($State) {
    if (!$State -or $State.status -ne 'running') { return $false }
    $processInfo = Get-Process -Id $State.pid -ErrorAction SilentlyContinue
    return ($null -ne $processInfo -and $processInfo.ProcessName -eq 'python')
}
$initial = Read-SeaSliceJson $live
if (!$MonitorOnly -and !(Test-SeaSliceWorker $initial)) {
    $stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
    $log = Join-Path $folder "queue_$stamp.log"
    $errLog = Join-Path $folder "queue_$stamp.err"
    $worker = Start-Process -FilePath $python -WorkingDirectory $root -WindowStyle Hidden -PassThru -ArgumentList "-X utf8 -u scripts\run_$Suite.py" -RedirectStandardOutput $log -RedirectStandardError $errLog
    Write-Host ("Starting SeaSlice queue, PID {0}. Log: {1}" -f $worker.Id, $log) -ForegroundColor Cyan
    for ($tryIndex = 0; $tryIndex -lt 60; $tryIndex++) {
        Start-Sleep -Milliseconds 500
        $s = Read-SeaSliceJson $live
        if ($s.pid -eq $worker.Id) { break }
        if ($worker.HasExited) { Get-Content -LiteralPath $errLog -Tail 12; throw 'Queue failed to start.' }
    }
}
Write-Host '====================================================================' -ForegroundColor Cyan
Write-Host "   SeaSlice $Suite   |   Local GPU 0" -ForegroundColor White
Write-Host '   UIEB 120  /  UFO 180  /  LSUI 160  /  EUVP-S 120  /  EUVP-D 80' -ForegroundColor Cyan
Write-Host '   Batch 8  |  256 x 256  |  BF16  |  EMA best PSNR'
Write-Host '   Closing this viewer does not stop the queue. Checkpoints every 5 epochs.' -ForegroundColor DarkGray
Write-Host '====================================================================' -ForegroundColor Cyan
$prevStep = -1
$prevEpoch = -1
$prevMessage = ''
while ($true) {
    $s = Read-SeaSliceJson $live
    if (!$s) { Start-Sleep -Seconds 1; continue }
    $tag = ("{0}  /  {1}  /  {2}" -f $s.model, $s.dataset, $s.phase).ToUpper()
    if ($s.seed) { $tag += "  /  SEED $($s.seed)" }
    if ($s.step -ne $prevStep) {
        $prevStep = $s.step
        $prevEpoch = -1
        Write-Host ("`n[{0}]  STEP {1}/{2}    {3}" -f (Get-Date -Format 'HH:mm:ss'), $s.step, $s.total, $tag) -ForegroundColor Yellow
    }
    if ($s.status -ne 'running' -or !(Test-SeaSliceWorker $s)) { break }
    $Host.UI.RawUI.WindowTitle = "SeaSlice   $tag   |   $($s.step)/$($s.total)"
    $detail = [string]$s.detail
    $percent = -1
    $line = 'Loading model and dataset...'
    if ($s.phase -eq 'train') {
        $statusFile = if ($s.statusFile) { $s.statusFile } else { Join-Path $PSScriptRoot "versions\$($s.model)\$($s.dataset)\status.json" }
        $stat = Read-SeaSliceJson $statusFile
        if ($stat) {
            $percent = [Math]::Floor(100*$stat.epoch/$stat.epochs)
            $line = ("Epoch {0}/{1}   Loss {2:F5}   Best {3:F3} dB @ {4}   ETA {5:F1} min" -f $stat.epoch,$stat.epochs,$stat.train_loss,$stat.best_val_psnr,$stat.best_epoch,$stat.eta_min)
            if ($stat.epoch -ne $prevEpoch) {
                $prevEpoch = $stat.epoch
                if ($null -ne $stat.val_psnr) {
                    Write-Host ("{0}   |  Val {1:F3} dB   SSIM {2:F4}" -f $line,$stat.val_psnr,$stat.val_ssim) -ForegroundColor Green
                } else { Write-Host $line -ForegroundColor Gray }
            }
        }
    } else {
        $line = if ($s.phase -eq 'analysis') { "Analysis  $($s.dataset)" } else { 'Evaluating selected EMA and saving metrics' }
        if ($detail -ne $prevMessage) { Write-Host $detail -ForegroundColor Green; $prevMessage = $detail }
    }
    Write-Progress -Id 1 -Activity "SeaSlice $Suite    $tag    |    Step $($s.step) of $($s.total)" -Status $line -CurrentOperation $detail -PercentComplete $percent
    Start-Sleep -Seconds 1
}
Write-Progress -Id 1 -Activity "SeaSlice $Suite" -Completed
if ($s.status -eq 'finished') {
    Write-Host $s.detail -ForegroundColor Green
    Get-Content -LiteralPath (Join-Path $folder 'results.md') -Encoding UTF8
} else {
    Write-Host ("Stopped   {0}   {1}" -f $tag, $s.detail) -ForegroundColor Red
    Write-Host "Logs in $folder. Run .\outputs\launch_v16_all5.ps1 -Suite $Suite again to resume."
}
