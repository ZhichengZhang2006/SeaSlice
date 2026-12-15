$Host.UI.RawUI.WindowTitle = "SeaSlice-Pro (293.7K) [Stage 3] UIEB Verification (300 epochs)"
Set-Location "C:\Users\Zhingcheng Zhang\Desktop\SeaSlice"
$py = "D:\Anaconda\envs\mmcv\python.exe"

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host " [Stage 3] SeaSlice-Pro (293.74K) on UIEB (300 ep, bs=8x2)" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan

& $py -u scripts\train.py `
    --model seaslice_pro --c 32 --c_ref 16 --grid_size 32 --grid_depth 12 --dataset uieb `
    --epochs 300 --batch_size 8 --grad_accum 2 --lr 2e-3 --warmup_epochs 5 `
    --drop_path 0.05 --weight_decay 1e-4 --mixup_prob 0.0 --use_vgg --seed 42 `
    --out_dir outputs\pro_uieb

$code = $LASTEXITCODE
Set-Content -Path "outputs\pro_uieb_DONE.txt" -Value "exit=$code"
Write-Host ""
Write-Host ">>> UIEB SeaSlice-Pro (293.7K) finished (exit=$code). Window stays open." -ForegroundColor Green
