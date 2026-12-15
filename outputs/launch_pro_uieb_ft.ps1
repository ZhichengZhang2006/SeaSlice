$Host.UI.RawUI.WindowTitle = "SeaSlice-Pro (293.7K) [Stage 2] UIEB Fine-Tune (120 epochs)"
Set-Location "C:\Users\Zhingcheng Zhang\Desktop\SeaSlice"
$py = "D:\Anaconda\envs\mmcv\python.exe"

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host " [Stage 2] SeaSlice-Pro UIEB Convergence (resume -> 120 ep)" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan

& $py -u scripts\train.py `
    --model seaslice_pro --c 32 --c_ref 16 --grid_size 32 --grid_depth 12 --dataset uieb `
    --resume outputs\pro_uieb\best.pt --eval_size 256 `
    --epochs 120 --batch_size 12 --lr 8e-4 --warmup_epochs 3 `
    --drop_path 0.05 --weight_decay 1e-4 --mixup_prob 0.0 --use_vgg --seed 42 `
    --out_dir outputs\pro_uieb_final

$code = $LASTEXITCODE
Set-Content -Path "outputs\pro_uieb_final_DONE.txt" -Value "exit=$code"
Write-Host ""
Write-Host ">>> UIEB Fine-Tune finished (exit=$code). Window stays open." -ForegroundColor Green
