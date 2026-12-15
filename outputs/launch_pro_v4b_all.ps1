$env:PYTHONUNBUFFERED = "1"
$py = "D:\Anaconda\envs\mmcv\python.exe"
$base = "outputs\versions\v4b_pro_296k_spectral_reg"

Write-Host "=== [1/4] Training SeaSlice-Pro v4b on UFO-120 (140 ep, patience 35) ===" -ForegroundColor Cyan
& $py scripts\train.py --model seaslice_pro --dataset ufo --c 32 --c_ref 32 --grid_size 32 --grid_depth 12 --epochs 140 --batch_size 8 --lr 1.5e-3 --warmup_epochs 5 --drop_path 0.05 --weight_decay 2e-4 --val_every 10 --patience 35 --eval_size 256 --use_vgg --out_dir "$base\ufo"

Write-Host "=== [2/4] Training SeaSlice-Pro v4b on EUVP-s (100 ep, patience 30) ===" -ForegroundColor Cyan
& $py scripts\train.py --model seaslice_pro --dataset euvp_s --c 32 --c_ref 32 --grid_size 32 --grid_depth 12 --epochs 100 --batch_size 8 --lr 1.5e-3 --warmup_epochs 5 --drop_path 0.05 --weight_decay 2e-4 --val_every 10 --patience 30 --eval_size 256 --use_vgg --out_dir "$base\euvp_s"

Write-Host "=== [3/4] Training SeaSlice-Pro v4b on LSUI (80 ep, patience 24) ===" -ForegroundColor Cyan
& $py scripts\train.py --model seaslice_pro --dataset lsui --c 32 --c_ref 32 --grid_size 32 --grid_depth 12 --epochs 80 --batch_size 8 --lr 1.5e-3 --warmup_epochs 5 --drop_path 0.05 --weight_decay 2e-4 --val_every 8 --patience 24 --eval_size 256 --use_vgg --out_dir "$base\lsui"

Write-Host "=== [4/4] Training SeaSlice-Pro v4b on EUVP-d (50 ep, patience 15) ===" -ForegroundColor Cyan
& $py scripts\train.py --model seaslice_pro --dataset euvp_d --c 32 --c_ref 32 --grid_size 32 --grid_depth 12 --epochs 50 --batch_size 8 --lr 1.5e-3 --warmup_epochs 5 --drop_path 0.05 --weight_decay 2e-4 --val_every 5 --patience 15 --eval_size 256 --use_vgg --out_dir "$base\euvp_d"

Write-Host "=== ALL 4 REMAINING DATASETS FINISHED ===" -ForegroundColor Green
