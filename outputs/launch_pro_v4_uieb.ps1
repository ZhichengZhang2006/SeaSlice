$env:PYTHONUNBUFFERED = "1"
Write-Host "=== Launching SeaSlice-Pro v4 (295.75K, Stage-1 Deep Sup + Anti-Overfit) on UIEB ===" -ForegroundColor Cyan
& "D:\Anaconda\envs\mmcv\python.exe" scripts\train.py --model seaslice_pro --dataset uieb --c 32 --c_ref 32 --grid_size 32 --grid_depth 12 --epochs 140 --batch_size 8 --lr 1.5e-3 --warmup_epochs 5 --drop_path 0.10 --weight_decay 5e-4 --val_every 5 --eval_size 256 --use_vgg --out_dir outputs\pro_uieb
Write-Host "=== UIEB v4 Retrain Finished ===" -ForegroundColor Green
