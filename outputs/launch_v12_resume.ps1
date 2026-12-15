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
        [string]$LR,
        [string]$Warmup,
        [string]$Aug,
        [string]$DP,
        [string]$WD,
        [string]$Resume = ""
    )
    if (!(Test-Path "$Out\DONE.json")) {
        $PyArgsList = @(
            "scripts\train.py",
            "--model", $ModelName,
            "--dataset", $DS,
            "--epochs", $Ep,
            "--batch_size", "8",
            "--lr", $LR,
            "--warmup_epochs", $Warmup,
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
        if ($Resume -ne "") {
            $PyArgsList += @("--resume", $Resume)
        }
        Run-Step "Train $ModelName on $DS ($Ep ep, bs=8, VGG@256)" $PyArgsList
    }
}

Write-Host "================ RESUME UFO: v12_closedloop_ortho / ufo_cont (80 ep from Ep60, bs=8, VGG@256) ================" -ForegroundColor Yellow
$OutUfo = "outputs\versions\v12_closedloop_ortho\ufo_cont"
Run-TrainJob -ModelName "v12_closedloop_ortho" -DS "ufo" -Out $OutUfo -Ep "80" -LR "1.0e-3" -Warmup "3" -Aug "256" -DP "0.05" -WD "2e-4" -Resume "outputs\versions\v12_closedloop_ortho\ufo\best.pt"
if (!(Test-Path "$OutUfo\eval_full.json")) {
    Run-Step "Eval v12_closedloop_ortho ufo_cont best.pt" @(
        "scripts\eval.py", "--ckpt", "$OutUfo\best.pt",
        "--paired", "ufo", "--unpaired", "u45", "ch60",
        "--eval_size", "256", "--lpips", "--niqe", "--out", "$OutUfo\eval_full.json"
    )
}
if (!(Test-Path "$OutUfo\eval_best_ssim.json")) {
    Run-Step "Eval v12_closedloop_ortho ufo_cont best_ssim.pt" @(
        "scripts\eval.py", "--ckpt", "$OutUfo\best_ssim.pt",
        "--paired", "ufo", "--unpaired", "u45", "ch60",
        "--eval_size", "256", "--lpips", "--niqe", "--out", "$OutUfo\eval_best_ssim.json"
    )
}

Write-Host "================ FULL SUITE: v12_closedloop_ortho / LSUI, EUVP-s, EUVP-d ================" -ForegroundColor Yellow
$OutL = "outputs\versions\v12_closedloop_ortho\lsui"
Run-TrainJob -ModelName "v12_closedloop_ortho" -DS "lsui" -Out $OutL -Ep "100" -LR "1.5e-3" -Warmup "5" -Aug "288" -DP "0.05" -WD "2e-4"
if (!(Test-Path "$OutL\eval_full.json")) {
    Run-Step "Eval v12_closedloop_ortho lsui best.pt" @(
        "scripts\eval.py", "--ckpt", "$OutL\best.pt",
        "--paired", "lsui", "uieb", "ufo", "euvp_s", "euvp_d",
        "--unpaired", "u45", "ch60", "euvp_unpaired",
        "--eval_size", "256", "--lpips", "--niqe", "--out", "$OutL\eval_full.json"
    )
}
if (!(Test-Path "$OutL\eval_best_ssim.json")) {
    Run-Step "Eval v12_closedloop_ortho lsui best_ssim.pt" @(
        "scripts\eval.py", "--ckpt", "$OutL\best_ssim.pt",
        "--paired", "lsui", "--unpaired", "u45", "ch60",
        "--eval_size", "256", "--lpips", "--niqe", "--out", "$OutL\eval_best_ssim.json"
    )
}
if (!(Test-Path "$OutL\eval_tta_stage1.json")) {
    Run-Step "Eval v12_closedloop_ortho lsui best.pt (fast Stage-1 TTA cross-domain)" @(
        "scripts\eval.py", "--ckpt", "$OutL\best.pt",
        "--paired", "uieb", "ufo", "euvp_s", "euvp_d",
        "--unpaired", "u45", "ch60", "euvp_unpaired",
        "--eval_size", "256", "--tta", "--tta_mode", "stage1", "--niqe", "--out", "$OutL\eval_tta_stage1.json"
    )
}

$OutS = "outputs\versions\v12_closedloop_ortho\euvp_s"
Run-TrainJob -ModelName "v12_closedloop_ortho" -DS "euvp_s" -Out $OutS -Ep "100" -LR "1.5e-3" -Warmup "5" -Aug "256" -DP "0.05" -WD "2e-4"
if (!(Test-Path "$OutS\eval_full.json")) {
    Run-Step "Eval v12_closedloop_ortho euvp_s best.pt" @(
        "scripts\eval.py", "--ckpt", "$OutS\best.pt",
        "--paired", "euvp_s", "--unpaired", "u45", "ch60",
        "--eval_size", "256", "--lpips", "--niqe", "--out", "$OutS\eval_full.json"
    )
}
if (!(Test-Path "$OutS\eval_best_ssim.json")) {
    Run-Step "Eval v12_closedloop_ortho euvp_s best_ssim.pt" @(
        "scripts\eval.py", "--ckpt", "$OutS\best_ssim.pt",
        "--paired", "euvp_s", "--unpaired", "u45", "ch60",
        "--eval_size", "256", "--lpips", "--niqe", "--out", "$OutS\eval_best_ssim.json"
    )
}

$OutD = "outputs\versions\v12_closedloop_ortho\euvp_d"
Run-TrainJob -ModelName "v12_closedloop_ortho" -DS "euvp_d" -Out $OutD -Ep "60" -LR "1.5e-3" -Warmup "5" -Aug "256" -DP "0.05" -WD "2e-4"
if (!(Test-Path "$OutD\eval_full.json")) {
    Run-Step "Eval v12_closedloop_ortho euvp_d best.pt" @(
        "scripts\eval.py", "--ckpt", "$OutD\best.pt",
        "--paired", "euvp_d", "--unpaired", "u45", "ch60",
        "--eval_size", "256", "--lpips", "--niqe", "--out", "$OutD\eval_full.json"
    )
}
if (!(Test-Path "$OutD\eval_best_ssim.json")) {
    Run-Step "Eval v12_closedloop_ortho euvp_d best_ssim.pt" @(
        "scripts\eval.py", "--ckpt", "$OutD\best_ssim.pt",
        "--paired", "euvp_d", "--unpaired", "u45", "ch60",
        "--eval_size", "256", "--lpips", "--niqe", "--out", "$OutD\eval_best_ssim.json"
    )
}

Write-Host ("[{0}] ALL STRICT SINGLE-DATASET v12_closedloop_ortho RUNS COMPLETE!" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss")) -ForegroundColor Green
