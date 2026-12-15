$Host.UI.RawUI.WindowTitle = "SeaSlice-Pro (293.7K) Full 5-Dataset Suite"
Set-Location "C:\Users\Zhingcheng Zhang\Desktop\SeaSlice"
$py = "D:\Anaconda\envs\mmcv\python.exe"

$runs = @(
    @("1/5 UIEB Low-LR Polish (40 ep)", "--model seaslice_pro --c 32 --c_ref 16 --grid_size 32 --grid_depth 12 --dataset uieb --resume outputs\pro_uieb\best.pt --eval_size 256 --epochs 40 --batch_size 12 --lr 2e-4 --warmup_epochs 2 --val_every 5 --drop_path 0.05 --weight_decay 1e-4 --mixup_prob 0.0 --use_vgg --seed 42 --out_dir outputs\pro_uieb_final"),
    @("2/5 UFO-120 (120 ep)",           "--model seaslice_pro --c 32 --c_ref 16 --grid_size 32 --grid_depth 12 --dataset ufo --eval_size 256 --epochs 120 --batch_size 12 --lr 1.8e-3 --warmup_epochs 5 --val_every 10 --drop_path 0.05 --weight_decay 1e-4 --mixup_prob 0.0 --use_vgg --seed 42 --out_dir outputs\pro_ufo"),
    @("3/5 EUVP-s (100 ep)",            "--model seaslice_pro --c 32 --c_ref 16 --grid_size 32 --grid_depth 12 --dataset euvp_s --eval_size 256 --epochs 100 --batch_size 12 --lr 1.8e-3 --warmup_epochs 5 --val_every 10 --drop_path 0.05 --weight_decay 1e-4 --mixup_prob 0.0 --use_vgg --seed 42 --out_dir outputs\pro_euvp_s"),
    @("4/5 LSUI (80 ep)",               "--model seaslice_pro --c 32 --c_ref 16 --grid_size 32 --grid_depth 12 --dataset lsui --eval_size 256 --epochs 80 --batch_size 12 --lr 1.8e-3 --warmup_epochs 5 --val_every 10 --drop_path 0.05 --weight_decay 1e-4 --mixup_prob 0.0 --use_vgg --seed 42 --out_dir outputs\pro_lsui"),
    @("5/5 EUVP-d (60 ep)",             "--model seaslice_pro --c 32 --c_ref 16 --grid_size 32 --grid_depth 12 --dataset euvp_d --eval_size 256 --epochs 60 --batch_size 12 --lr 1.8e-3 --warmup_epochs 5 --val_every 10 --drop_path 0.05 --weight_decay 1e-4 --mixup_prob 0.0 --use_vgg --seed 42 --out_dir outputs\pro_euvp_d")
)

foreach ($r in $runs) {
    $label = $r[0]
    $argStr = $r[1] -split '\s+'
    $outDir = $argStr[-1]
    if (Test-Path "$outDir\DONE.json") {
        Write-Host ">>> Skipping [$label] (already DONE)" -ForegroundColor Yellow
        continue
    }
    Write-Host ""
    Write-Host "============================================================" -ForegroundColor Cyan
    Write-Host " [Full Suite] $label" -ForegroundColor Cyan
    Write-Host "============================================================" -ForegroundColor Cyan
    & $py -u scripts\train.py @argStr
    if ($LASTEXITCODE -ne 0) {
        Write-Host "ERROR in $label (exit=$LASTEXITCODE)" -ForegroundColor Red
        Set-Content -Path "outputs\pro_full_suite_DONE.txt" -Value "error=$LASTEXITCODE at $label"
        exit $LASTEXITCODE
    }
}

Set-Content -Path "outputs\pro_full_suite_DONE.txt" -Value "exit=0"
Write-Host ""
Write-Host ">>> ALL 5 BENCHMARK DATASETS TRAINING COMPLETE!" -ForegroundColor Green
