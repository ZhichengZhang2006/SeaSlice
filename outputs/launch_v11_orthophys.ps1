$ErrorActionPreference = "Stop"
$PY = "D:\Anaconda\envs\mmcv\python.exe"
$env:PYTHONUTF8 = "1"
Set-Location "C:\Users\Zhingcheng Zhang\Desktop\SeaSlice"

function Run-Step {
    param([string]$Label, [string[]]$PyArgs)
    Write-Host ("[{0}] >>> {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $Label) -ForegroundColor Cyan
    & $PY @PyArgs
    if ($LASTEXITCODE -ne 0) {
        Write-Host ("[{0}] FAILED ($LASTEXITCODE): {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $Label) -ForegroundColor Red
        exit $LASTEXITCODE
    }
}

function Run-TrainJob {
    param(
        [string]$ModelName,
        [string]$DS,
        [string]$Out,
        [string]$Ep,
        [string]$Aug,
        [string]$DP,
        [string]$WD
    )
    if (!(Test-Path "$Out\DONE.json")) {
        Run-Step "Train $ModelName on $DS ($Ep ep, bs=8, VGG@256)" @(
            "scripts\train.py",
            "--model", $ModelName,
            "--dataset", $DS,
            "--epochs", $Ep,
            "--batch_size", "8",
            "--lr", "1.5e-3",
            "--size", "256",
            "--aug_size", $Aug,
            "--eval_size", "256",
            "--gpu_aug",
            "--amp_dtype", "bf16",
            "--val_every", "10",
            "--val_bs", "16",
            "--drop_path", $DP,
            "--weight_decay", $WD,
            "--use_vgg",
            "--out_dir", $Out
        )
    }
}

Write-Host "================ GATE 1: v11_orthophys / uieb (140 ep, bs=8, full-res VGG) ================" -ForegroundColor Yellow
$OutG1 = "outputs\versions\v11_orthophys\uieb"
Run-TrainJob -ModelName "v11_orthophys" -DS "uieb" -Out $OutG1 -Ep "140" -Aug "288" -DP "0.08" -WD "3e-4"
if (!(Test-Path "$OutG1\eval_full.json")) {
    Run-Step "Eval v11_orthophys uieb best.pt (no TTA)" @(
        "scripts\eval.py", "--ckpt", "$OutG1\best.pt",
        "--paired", "uieb", "lsui", "ufo", "euvp_s", "euvp_d",
        "--unpaired", "u45", "ch60", "euvp_unpaired",
        "--eval_size", "256", "--lpips", "--niqe", "--out", "$OutG1\eval_full.json"
    )
}
if (!(Test-Path "$OutG1\eval_best_ssim.json")) {
    Run-Step "Eval v11_orthophys uieb best_ssim.pt (no TTA)" @(
        "scripts\eval.py", "--ckpt", "$OutG1\best_ssim.pt",
        "--paired", "uieb", "lsui", "ufo", "euvp_s", "euvp_d",
        "--unpaired", "u45", "ch60", "euvp_unpaired",
        "--eval_size", "256", "--lpips", "--niqe", "--out", "$OutG1\eval_best_ssim.json"
    )
}
if (!(Test-Path "$OutG1\eval_tta_stage1.json")) {
    Run-Step "Eval v11_orthophys uieb best.pt (fast Stage-1 TTA)" @(
        "scripts\eval.py", "--ckpt", "$OutG1\best.pt",
        "--paired", "uieb", "lsui", "ufo", "euvp_s", "euvp_d",
        "--unpaired", "u45", "ch60", "euvp_unpaired",
        "--eval_size", "256", "--tta", "--tta_mode", "stage1", "--niqe", "--out", "$OutG1\eval_tta_stage1.json"
    )
}
if (!(Test-Path "$OutG1\eval_tta_full.json")) {
    Run-Step "Eval v11_orthophys uieb best.pt (full-net TTA)" @(
        "scripts\eval.py", "--ckpt", "$OutG1\best.pt",
        "--paired", "uieb", "lsui", "ufo", "euvp_s", "euvp_d",
        "--unpaired", "u45", "ch60", "euvp_unpaired",
        "--eval_size", "256", "--tta", "--tta_mode", "full", "--niqe", "--out", "$OutG1\eval_tta_full.json"
    )
}
Run-Step "Audit ORL/PTR on v11_orthophys/uieb" @(
    "scripts\measure_controllability.py",
    "--ckpt", "v11_orthophys", "$OutG1\best.pt"
)

Write-Host "================ GATE 2: v11_orthophys / ufo (140 ep, bs=8, full-res VGG) ================" -ForegroundColor Yellow
$OutG2 = "outputs\versions\v11_orthophys\ufo"
Run-TrainJob -ModelName "v11_orthophys" -DS "ufo" -Out $OutG2 -Ep "140" -Aug "256" -DP "0.05" -WD "2e-4"
if (!(Test-Path "$OutG2\eval_full.json")) {
    Run-Step "Eval v11_orthophys ufo best.pt" @(
        "scripts\eval.py", "--ckpt", "$OutG2\best.pt",
        "--paired", "ufo", "--unpaired", "u45", "ch60",
        "--eval_size", "256", "--lpips", "--niqe", "--out", "$OutG2\eval_full.json"
    )
}
if (!(Test-Path "$OutG2\eval_best_ssim.json")) {
    Run-Step "Eval v11_orthophys ufo best_ssim.pt" @(
        "scripts\eval.py", "--ckpt", "$OutG2\best_ssim.pt",
        "--paired", "ufo", "--unpaired", "u45", "ch60",
        "--eval_size", "256", "--lpips", "--niqe", "--out", "$OutG2\eval_best_ssim.json"
    )
}

Write-Host "================ GATE 3: v11_no_ortho / uieb Ablation (140 ep, bs=8, full-res VGG) ================" -ForegroundColor Yellow
$OutG3 = "outputs\versions\v11_no_ortho\uieb"
Run-TrainJob -ModelName "v11_no_ortho" -DS "uieb" -Out $OutG3 -Ep "140" -Aug "288" -DP "0.08" -WD "3e-4"
if (!(Test-Path "$OutG3\eval_full.json")) {
    Run-Step "Eval v11_no_ortho uieb best.pt (no TTA)" @(
        "scripts\eval.py", "--ckpt", "$OutG3\best.pt",
        "--paired", "uieb", "lsui", "ufo", "euvp_s", "euvp_d",
        "--unpaired", "u45", "ch60", "euvp_unpaired",
        "--eval_size", "256", "--lpips", "--niqe", "--out", "$OutG3\eval_full.json"
    )
}
if (!(Test-Path "$OutG3\eval_best_ssim.json")) {
    Run-Step "Eval v11_no_ortho uieb best_ssim.pt (no TTA)" @(
        "scripts\eval.py", "--ckpt", "$OutG3\best_ssim.pt",
        "--paired", "uieb", "lsui", "ufo", "euvp_s", "euvp_d",
        "--unpaired", "u45", "ch60", "euvp_unpaired",
        "--eval_size", "256", "--lpips", "--niqe", "--out", "$OutG3\eval_best_ssim.json"
    )
}
if (!(Test-Path "$OutG3\eval_tta_stage1.json")) {
    Run-Step "Eval v11_no_ortho uieb best.pt (fast Stage-1 TTA)" @(
        "scripts\eval.py", "--ckpt", "$OutG3\best.pt",
        "--paired", "uieb", "lsui", "ufo", "euvp_s", "euvp_d",
        "--unpaired", "u45", "ch60", "euvp_unpaired",
        "--eval_size", "256", "--tta", "--tta_mode", "stage1", "--niqe", "--out", "$OutG3\eval_tta_stage1.json"
    )
}
if (!(Test-Path "$OutG3\eval_tta_full.json")) {
    Run-Step "Eval v11_no_ortho uieb best.pt (full-net TTA)" @(
        "scripts\eval.py", "--ckpt", "$OutG3\best.pt",
        "--paired", "uieb", "lsui", "ufo", "euvp_s", "euvp_d",
        "--unpaired", "u45", "ch60", "euvp_unpaired",
        "--eval_size", "256", "--tta", "--tta_mode", "full", "--niqe", "--out", "$OutG3\eval_tta_full.json"
    )
}
Run-Step "Audit ORL/PTR on v11_no_ortho/uieb" @(
    "scripts\measure_controllability.py",
    "--ckpt", "v11_no_ortho", "$OutG3\best.pt"
)

Write-Host "================ FULL SUITE: v11_orthophys / LSUI, EUVP-s, EUVP-d ================" -ForegroundColor Yellow
$OutL = "outputs\versions\v11_orthophys\lsui"
Run-TrainJob -ModelName "v11_orthophys" -DS "lsui" -Out $OutL -Ep "100" -Aug "288" -DP "0.05" -WD "2e-4"
if (!(Test-Path "$OutL\eval_full.json")) {
    Run-Step "Eval v11_orthophys lsui best.pt" @(
        "scripts\eval.py", "--ckpt", "$OutL\best.pt",
        "--paired", "lsui", "uieb", "ufo", "euvp_s", "euvp_d",
        "--unpaired", "u45", "ch60", "euvp_unpaired",
        "--eval_size", "256", "--lpips", "--niqe", "--out", "$OutL\eval_full.json"
    )
}
if (!(Test-Path "$OutL\eval_tta_stage1.json")) {
    Run-Step "Eval v11_orthophys lsui best.pt (fast Stage-1 TTA cross-domain)" @(
        "scripts\eval.py", "--ckpt", "$OutL\best.pt",
        "--paired", "uieb", "ufo", "euvp_s", "euvp_d",
        "--unpaired", "u45", "ch60", "euvp_unpaired",
        "--eval_size", "256", "--tta", "--tta_mode", "stage1", "--niqe", "--out", "$OutL\eval_tta_stage1.json"
    )
}

$OutS = "outputs\versions\v11_orthophys\euvp_s"
Run-TrainJob -ModelName "v11_orthophys" -DS "euvp_s" -Out $OutS -Ep "100" -Aug "256" -DP "0.05" -WD "2e-4"
if (!(Test-Path "$OutS\eval_full.json")) {
    Run-Step "Eval v11_orthophys euvp_s best.pt" @(
        "scripts\eval.py", "--ckpt", "$OutS\best.pt",
        "--paired", "euvp_s", "--unpaired", "u45", "ch60",
        "--eval_size", "256", "--lpips", "--niqe", "--out", "$OutS\eval_full.json"
    )
}

$OutD = "outputs\versions\v11_orthophys\euvp_d"
Run-TrainJob -ModelName "v11_orthophys" -DS "euvp_d" -Out $OutD -Ep "60" -Aug "256" -DP "0.05" -WD "2e-4"
if (!(Test-Path "$OutD\eval_full.json")) {
    Run-Step "Eval v11_orthophys euvp_d best.pt" @(
        "scripts\eval.py", "--ckpt", "$OutD\best.pt",
        "--paired", "euvp_d", "--unpaired", "u45", "ch60",
        "--eval_size", "256", "--lpips", "--niqe", "--out", "$OutD\eval_full.json"
    )
}

Write-Host ("[{0}] ALL STRICT SINGLE-DATASET v11_orthophys & v11_no_ortho GATES COMPLETE!" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss")) -ForegroundColor Green
