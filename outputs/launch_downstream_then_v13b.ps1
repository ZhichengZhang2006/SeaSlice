$ErrorActionPreference = "Stop"
$PY = "D:\Anaconda\envs\mmcv\python.exe"
$env:PYTHONUTF8 = "1"
Set-Location "C:\Users\Zhingcheng Zhang\Desktop\SeaSlice"

$DownDir = "outputs\versions\v13b_fast_closedloop_ortho\downstream"
$DownFlag = Join-Path $DownDir "DOWNSTREAM_DONE.flag"

if (!(Test-Path $DownFlag)) {
    Write-Host ("[{0}] >>> Starting Downstream Validation (Canny + SIFT + DUO YOLOv5s 300ep)" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss")) -ForegroundColor Cyan
    & $PY "scripts\eval_downstream.py" --ckpt "outputs\versions\v13b_fast_closedloop_ortho\uieb\best.pt" --out_dir $DownDir --weights "weights\yolov5su.pt" --seed 42 --epochs 300 --batch 16 --imgsz 640
    if ($LASTEXITCODE -ne 0) {
        Write-Host ("[{0}] FAILED ($LASTEXITCODE): Downstream Validation" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss")) -ForegroundColor Red
        exit $LASTEXITCODE
    }
} else {
    Write-Host "[SKIP] $DownFlag exists" -ForegroundColor DarkGray
}

Write-Host ("[{0}] >>> Chaining remaining v13b 5-dataset suite..." -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss")) -ForegroundColor Cyan
& "outputs\launch_v13b_all5.ps1"
