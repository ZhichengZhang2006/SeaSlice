$env:PYTHONUNBUFFERED = "1"
Write-Host "=== Resuming SeaSlice-Pro v4b UIEB from Ep 40 (val=23.16) into outputs\versions\v4b_pro_296k_spectral_reg\uieb ===" -ForegroundColor Cyan
& "D:\Anaconda\envs\mmcv\python.exe" scripts\train.py --model seaslice_pro --dataset uieb --c 32 --c_ref 32 --grid_size 32 --grid_depth 12 --epochs 100 --batch_size 8 --lr 1.1e-3 --warmup_epochs 2 --drop_path 0.10 --weight_decay 5e-4 --val_every 5 --patience 30 --eval_size 256 --use_vgg --resume outputs\pro_uieb\best.pt --out_dir outputs\versions\v4b_pro_296k_spectral_reg\uieb
Write-Host "=== UIEB v4b Resumed Run Finished ===" -ForegroundColor Green
