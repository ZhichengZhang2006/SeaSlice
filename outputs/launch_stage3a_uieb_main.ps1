$Host.UI.RawUI.WindowTitle = "SeaSlice [Stage 3a] UIEB Main - SeaSlice-Tiny (c=32)"
Set-Location "C:\Users\Zhingcheng Zhang\Desktop\SeaSlice"
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host " [Stage 3a] Training SeaSlice-Tiny (c=32) on UIEB (200 ep)" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan

& "D:\Anaconda\envs\mmcv\python.exe" -u scripts\train.py `
    --model seaslice --c 32 --dataset uieb `
    --epochs 200 --batch_size 16 --lr 2e-3 --seed 42 `
    --out_dir outputs\uieb_seaslice_tiny

$code = $LASTEXITCODE
Set-Content -Path "outputs\stage3a_DONE.txt" -Value "exit=$code"
Write-Host ""
Write-Host ">>> Stage 3a finished (exit=$code). Window stays open for inspection." -ForegroundColor Green
