$env:PYTHONUNBUFFERED = "1"
$py = "D:\Anaconda\envs\mmcv\python.exe"
$base = "outputs\versions\v4b_pro_296k_spectral_reg"

Write-Host "=== [1/2] Training SeaSlice-Pro v4b on EUVP-d (50 ep, patience 15) ===" -ForegroundColor Cyan
& $py scripts\train.py --model seaslice_pro --dataset euvp_d --c 32 --c_ref 32 --grid_size 32 --grid_depth 12 --epochs 50 --batch_size 8 --lr 1.5e-3 --warmup_epochs 5 --drop_path 0.05 --weight_decay 2e-4 --val_every 5 --patience 15 --eval_size 256 --use_vgg --out_dir "$base\euvp_d"

Write-Host "=== [2/2] Warm-Restart Resuming LSUI v4b from Ep 64 (100 ep, patience 30) ===" -ForegroundColor Cyan
& $py scripts\train.py --model seaslice_pro --dataset lsui --c 32 --c_ref 32 --grid_size 32 --grid_depth 12 --epochs 100 --batch_size 8 --lr 1.0e-3 --warmup_epochs 3 --drop_path 0.05 --weight_decay 2e-4 --val_every 10 --patience 30 --eval_size 256 --use_vgg --resume "$base\lsui\best.pt" --out_dir "$base\lsui_cont"

Write-Host "=== PART 2 (EUVP-d + LSUI_CONT) FINISHED ===" -ForegroundColor Green
