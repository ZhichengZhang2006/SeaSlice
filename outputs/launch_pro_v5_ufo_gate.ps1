$env:PYTHONUNBUFFERED = "1"
$py = "D:\Anaconda\envs\mmcv\python.exe"
Write-Host "=== Launching SeaSlice-Pro v5 (297.96K, n_steps=2 Unrolled) Gate on UFO-120 ===" -ForegroundColor Cyan
& $py scripts\train.py --model seaslice_pro --n_steps 2 --dataset ufo --c 32 --c_ref 32 --grid_size 32 --grid_depth 12 --epochs 60 --batch_size 4 --grad_accum 2 --lr 6e-4 --warmup_epochs 3 --drop_path 0.05 --weight_decay 2e-4 --val_every 5 --patience 20 --eval_size 256 --use_vgg --resume outputs\versions\v4b_pro_296k_spectral_reg\ufo\best.pt --out_dir outputs\versions\v5_pro_298k_unrolled\ufo
Write-Host "=== UFO v5 Gate Finished ===" -ForegroundColor Green
