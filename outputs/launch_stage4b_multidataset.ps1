$Host.UI.RawUI.WindowTitle = "SeaSlice [Stage 4b] Per-Dataset Benchmarks: UFO-120, EUVP-s, EUVP-d (12 runs)"
Set-Location "C:\Users\Zhingcheng Zhang\Desktop\SeaSlice"
$py = "D:\Anaconda\envs\mmcv\python.exe"

$runs = @(
    @("1/12  UFO-120 SeaSlice-Tiny",  "--model seaslice --c 32 --scan_mode none --dataset ufo --epochs 120 --batch_size 16 --lr 2e-3 --seed 42 --out_dir outputs\ufo_seaslice_tiny"),
    @("2/12  UFO-120 SeaSlice-Base",  "--model seaslice --c 48 --scan_mode none --dataset ufo --epochs 120 --batch_size 16 --lr 2e-3 --seed 42 --out_dir outputs\ufo_seaslice_base"),
    @("3/12  UFO-120 TinyUNet",       "--model tiny_unet --dataset ufo --epochs 120 --batch_size 16 --lr 2e-3 --seed 42 --out_dir outputs\ufo_tiny_unet"),
    @("4/12  UFO-120 ShallowUWnet",   "--model shallow_uwnet --dataset ufo --epochs 80 --batch_size 16 --lr 2e-3 --seed 42 --out_dir outputs\ufo_shallow_uwnet"),
    @("5/12  EUVP-s SeaSlice-Tiny",   "--model seaslice --c 32 --scan_mode none --dataset euvp_s --epochs 100 --batch_size 16 --lr 2e-3 --seed 42 --out_dir outputs\euvps_seaslice_tiny"),
    @("6/12  EUVP-s SeaSlice-Base",   "--model seaslice --c 48 --scan_mode none --dataset euvp_s --epochs 100 --batch_size 16 --lr 2e-3 --seed 42 --out_dir outputs\euvps_seaslice_base"),
    @("7/12  EUVP-s TinyUNet",        "--model tiny_unet --dataset euvp_s --epochs 100 --batch_size 16 --lr 2e-3 --seed 42 --out_dir outputs\euvps_tiny_unet"),
    @("8/12  EUVP-s ShallowUWnet",    "--model shallow_uwnet --dataset euvp_s --epochs 60 --batch_size 16 --lr 2e-3 --seed 42 --out_dir outputs\euvps_shallow_uwnet"),
    @("9/12  EUVP-d SeaSlice-Tiny",   "--model seaslice --c 32 --scan_mode none --dataset euvp_d --epochs 60 --batch_size 16 --lr 2e-3 --seed 42 --out_dir outputs\euvpd_seaslice_tiny"),
    @("10/12 EUVP-d SeaSlice-Base",   "--model seaslice --c 48 --scan_mode none --dataset euvp_d --epochs 60 --batch_size 16 --lr 2e-3 --seed 42 --out_dir outputs\euvpd_seaslice_base"),
    @("11/12 EUVP-d TinyUNet",        "--model tiny_unet --dataset euvp_d --epochs 60 --batch_size 16 --lr 2e-3 --seed 42 --out_dir outputs\euvpd_tiny_unet"),
    @("12/12 EUVP-d ShallowUWnet",    "--model shallow_uwnet --dataset euvp_d --epochs 40 --batch_size 16 --lr 2e-3 --seed 42 --out_dir outputs\euvpd_shallow_uwnet")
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
    Write-Host " [Stage 4b] $label" -ForegroundColor Cyan
    Write-Host "============================================================" -ForegroundColor Cyan
    & $py -u scripts\train.py @argStr
    if ($LASTEXITCODE -ne 0) {
        Write-Host "ERROR in $label (exit=$LASTEXITCODE)" -ForegroundColor Red
        Set-Content -Path "outputs\stage4b_DONE.txt" -Value "error=$LASTEXITCODE at $label"
        exit $LASTEXITCODE
    }
}

Set-Content -Path "outputs\stage4b_DONE.txt" -Value "exit=0"
Write-Host ""
Write-Host ">>> Stage 4b ALL 12 RUNS COMPLETE!" -ForegroundColor Green
