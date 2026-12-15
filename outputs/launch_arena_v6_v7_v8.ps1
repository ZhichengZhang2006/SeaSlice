$ErrorActionPreference = "Stop"
$PY = "D:\Anaconda\envs\mmcv\python.exe"
Set-Location "C:\Users\Zhingcheng Zhang\Desktop\SeaSlice"

$Models = @("v6_wavelet_hvi", "v7_implicit_spectral_hyper", "v8_neural_lut_strip")

function Run-Step {
    param([string]$Label, [string[]]$PyArgs)
    Write-Host ("[{0}] >>> {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $Label) -ForegroundColor Cyan
    & $PY @PyArgs
    if ($LASTEXITCODE -ne 0) {
        Write-Host ("[{0}] FAILED ($LASTEXITCODE): {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $Label) -ForegroundColor Red
        exit $LASTEXITCODE
    }
}

Write-Host "================ WAVE 1: UIEB (80 ep, bs=10, bf16, vgg_half) ================" -ForegroundColor Yellow
foreach ($M in $Models) {
    $OutDir = "outputs\versions\$M\uieb"
    if (!(Test-Path "$OutDir\DONE.json")) {
        Run-Step "Train $M on UIEB" @(
            "scripts\train.py",
            "--model", $M,
            "--dataset", "uieb",
            "--epochs", "80",
            "--batch_size", "10",
            "--lr", "2e-3",
            "--size", "256",
            "--aug_size", "288",
            "--eval_size", "256",
            "--gpu_aug",
            "--amp_dtype", "bf16",
            "--val_every", "10",
            "--val_bs", "16",
            "--drop_path", "0.08",
            "--weight_decay", "3e-4",
            "--use_vgg",
            "--vgg_half",
            "--out_dir", $OutDir
        )
    }
    if (!(Test-Path "$OutDir\eval_full.json")) {
        Run-Step "Eval $M UIEB best.pt (paired + 3 no-ref)" @(
            "scripts\eval.py",
            "--ckpt", "$OutDir\best.pt",
            "--paired", "uieb", "lsui", "euvp_s",
            "--unpaired", "u45", "ch60", "euvp_unpaired",
            "--eval_size", "256",
            "--lpips", "--niqe",
            "--out", "$OutDir\eval_full.json"
        )
    }
    if (!(Test-Path "$OutDir\eval_best_ssim.json")) {
        Run-Step "Eval $M UIEB best_ssim.pt (paired + 3 no-ref)" @(
            "scripts\eval.py",
            "--ckpt", "$OutDir\best_ssim.pt",
            "--paired", "uieb", "lsui", "euvp_s",
            "--unpaired", "u45", "ch60", "euvp_unpaired",
            "--eval_size", "256",
            "--lpips", "--niqe",
            "--out", "$OutDir\eval_best_ssim.json"
        )
    }
    if (!(Test-Path "$OutDir\eval_unpaired_tta.json")) {
        Run-Step "Eval $M UIEB best.pt TTA (3 no-ref)" @(
            "scripts\eval.py",
            "--ckpt", "$OutDir\best.pt",
            "--paired",
            "--unpaired", "u45", "ch60", "euvp_unpaired",
            "--tta", "--niqe",
            "--out", "$OutDir\eval_unpaired_tta.json"
        )
    }
}

Write-Host "================ WAVE 2: UFO-120 (80 ep, bs=10, bf16, vgg_half) ================" -ForegroundColor Yellow
foreach ($M in $Models) {
    $OutDir = "outputs\versions\$M\ufo"
    if (!(Test-Path "$OutDir\DONE.json")) {
        Run-Step "Train $M on UFO-120" @(
            "scripts\train.py",
            "--model", $M,
            "--dataset", "ufo",
            "--epochs", "80",
            "--batch_size", "10",
            "--lr", "2e-3",
            "--size", "256",
            "--aug_size", "256",
            "--eval_size", "256",
            "--gpu_aug",
            "--amp_dtype", "bf16",
            "--val_every", "10",
            "--val_bs", "16",
            "--drop_path", "0.05",
            "--weight_decay", "2e-4",
            "--use_vgg",
            "--vgg_half",
            "--out_dir", $OutDir
        )
    }
    if (!(Test-Path "$OutDir\eval_full.json")) {
        Run-Step "Eval $M UFO best.pt (paired + no-ref)" @(
            "scripts\eval.py",
            "--ckpt", "$OutDir\best.pt",
            "--paired", "ufo",
            "--unpaired", "u45", "ch60",
            "--eval_size", "256",
            "--lpips", "--niqe",
            "--out", "$OutDir\eval_full.json"
        )
    }
}

Write-Host "================ WAVE 3: LSUI (50 ep, bs=10, bf16, vgg_half) ================" -ForegroundColor Yellow
foreach ($M in $Models) {
    $OutDir = "outputs\versions\$M\lsui"
    if (!(Test-Path "$OutDir\DONE.json")) {
        Run-Step "Train $M on LSUI" @(
            "scripts\train.py",
            "--model", $M,
            "--dataset", "lsui",
            "--epochs", "50",
            "--batch_size", "10",
            "--lr", "2e-3",
            "--size", "256",
            "--aug_size", "288",
            "--eval_size", "256",
            "--gpu_aug",
            "--amp_dtype", "bf16",
            "--val_every", "10",
            "--val_bs", "16",
            "--drop_path", "0.05",
            "--weight_decay", "2e-4",
            "--use_vgg",
            "--vgg_half",
            "--out_dir", $OutDir
        )
    }
    if (!(Test-Path "$OutDir\eval_full.json")) {
        Run-Step "Eval $M LSUI best.pt (paired + zero-shot + 3 no-ref)" @(
            "scripts\eval.py",
            "--ckpt", "$OutDir\best.pt",
            "--paired", "lsui", "uieb", "euvp_s",
            "--unpaired", "u45", "ch60", "euvp_unpaired",
            "--eval_size", "256",
            "--lpips", "--niqe",
            "--out", "$OutDir\eval_full.json"
        )
    }
}

Write-Host ("[{0}] ALL WAVE 1-3 EXPLORATORY ARENA RUNS & EVALS COMPLETE!" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss")) -ForegroundColor Green
