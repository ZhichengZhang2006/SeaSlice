$env:PYTHONUNBUFFERED = "1"
$py = "D:\Anaconda\envs\mmcv\python.exe"
$base = "outputs\versions\v4b_pro_296k_spectral_reg"
Write-Host "=== Resuming SeaSlice-Pro v4b on EUVP-d from Ep 15 best_ssim.pt (35 ep, patience 15) ===" -ForegroundColor Cyan
& $py scripts\train.py --model seaslice_pro --dataset euvp_d --c 32 --c_ref 32 --grid_size 32 --grid_depth 12 --epochs 35 --batch_size 8 --lr 1.2e-3 --warmup_epochs 2 --drop_path 0.05 --weight_decay 2e-4 --val_every 5 --patience 15 --eval_size 256 --use_vgg --resume "$base\euvp_d\best_ssim.pt" --out_dir "$base\euvp_d_cont"
Write-Host "=== EUVP-d_cont FINISHED ===" -ForegroundColor Green
