$ErrorActionPreference = "Stop"
$PY = "D:\Anaconda\envs\mmcv\python.exe"
$env:PYTHONUTF8 = "1"
Set-Location "C:\Users\Zhingcheng Zhang\Desktop\SeaSlice"

$VerDir = "outputs\versions\v13b_fast_closedloop_ortho"
New-Item -ItemType Directory -Force -Path $VerDir | Out-Null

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
    param([string]$DS, [string]$Ep, [string]$Out)
    if (!(Test-Path "$Out\DONE.json")) {
        $PyArgsList = @(
            "scripts\train.py",
            "--model", "v13_fast_closedloop_ortho",
            "--dataset", $DS,
            "--epochs", $Ep,
            "--batch_size", "8",
            "--val_bs", "16",
            "--lr", "1.5e-3",
            "--warmup_epochs", "5",
            "--size", "256",
            "--aug_size", "272",
            "--eval_size", "256",
            "--gpu_aug",
            "--amp_dtype", "bf16",
            "--use_vgg",
            "--drop_path", "0.05",
            "--weight_decay", "2e-4",
            "--val_every", "10",
            "--seed", "42",
            "--auto_resume",
            "--save_ckpt_every", "5",
            "--out_dir", $Out
        )
        Run-Step "Train v13b on $DS ($Ep ep, bs=8, aug272->256, fp32 outro + null_drift)" $PyArgsList
    } else {
        Write-Host "[SKIP] $Out\DONE.json exists" -ForegroundColor DarkGray
    }
}

Write-Host "================ v13b_fast_closedloop_ortho: STRICT SINGLE-DATASET 5-BENCHMARK SUITE ================" -ForegroundColor Yellow

Run-TrainJob -DS "uieb"   -Ep "120" -Out "$VerDir\uieb"
Run-TrainJob -DS "ufo"    -Ep "180" -Out "$VerDir\ufo"
Run-TrainJob -DS "lsui"   -Ep "160" -Out "$VerDir\lsui"
Run-TrainJob -DS "euvp_s" -Ep "120" -Out "$VerDir\euvp_s"
Run-TrainJob -DS "euvp_d" -Ep "80"  -Out "$VerDir\euvp_d"

Write-Host "================ STRICT best.pt EVALUATIONS (@256 fp32, LPIPS + NIQE) ================" -ForegroundColor Yellow

if (!(Test-Path "$VerDir\eval_uieb.json")) {
    Run-Step "Eval v13b uieb/best.pt (no-TTA, all 5 paired + 3 unpaired)" @(
        "scripts\eval.py", "--ckpt", "$VerDir\uieb\best.pt",
        "--paired", "uieb", "lsui", "ufo", "euvp_s", "euvp_d",
        "--unpaired", "u45", "ch60", "euvp_unpaired",
        "--eval_size", "256", "--lpips", "--niqe",
        "--out", "$VerDir\eval_uieb.json"
    )
}
if (!(Test-Path "$VerDir\eval_uieb_tta.json")) {
    Run-Step "Eval v13b uieb/best.pt (fast Stage-1 TTA)" @(
        "scripts\eval.py", "--ckpt", "$VerDir\uieb\best.pt",
        "--paired", "uieb", "lsui", "ufo", "euvp_s", "euvp_d",
        "--unpaired", "u45", "ch60", "euvp_unpaired",
        "--eval_size", "256", "--tta", "--tta_mode", "stage1", "--lpips", "--niqe",
        "--out", "$VerDir\eval_uieb_tta.json"
    )
}
if (!(Test-Path "$VerDir\eval_ufo.json")) {
    Run-Step "Eval v13b ufo/best.pt" @(
        "scripts\eval.py", "--ckpt", "$VerDir\ufo\best.pt",
        "--paired", "ufo", "--unpaired",
        "--eval_size", "256", "--lpips", "--niqe",
        "--out", "$VerDir\eval_ufo.json"
    )
}
if (!(Test-Path "$VerDir\eval_lsui.json")) {
    Run-Step "Eval v13b lsui/best.pt" @(
        "scripts\eval.py", "--ckpt", "$VerDir\lsui\best.pt",
        "--paired", "lsui", "euvp_s", "--unpaired",
        "--eval_size", "256", "--lpips", "--niqe",
        "--out", "$VerDir\eval_lsui.json"
    )
}
if (!(Test-Path "$VerDir\eval_euvp_s.json")) {
    Run-Step "Eval v13b euvp_s/best.pt" @(
        "scripts\eval.py", "--ckpt", "$VerDir\euvp_s\best.pt",
        "--paired", "euvp_s", "--unpaired",
        "--eval_size", "256", "--lpips", "--niqe",
        "--out", "$VerDir\eval_euvp_s.json"
    )
}
if (!(Test-Path "$VerDir\eval_euvp_d.json")) {
    Run-Step "Eval v13b euvp_d/best.pt" @(
        "scripts\eval.py", "--ckpt", "$VerDir\euvp_d\best.pt",
        "--paired", "euvp_d", "--unpaired",
        "--eval_size", "256", "--lpips", "--niqe",
        "--out", "$VerDir\eval_euvp_d.json"
    )
}

Run-Step "Audit Stage-2 optical controllability (ORL & PTR)" @(
    "scripts\measure_controllability.py",
    "--ckpt", "v13b_fast_closedloop_ortho", "$VerDir\uieb\best.pt"
)

Run-Step "Compute strict v13b scorecard vs WWE-UIE (WACV-2026)" @(
    "scripts\score_vs_wwe.py", "--mode", "v13b"
)

$doneStamp = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
Set-Content -Path "$VerDir\SUITE_DONE.flag" -Value "COMPLETED $doneStamp" -Encoding UTF8
Write-Host ("[{0}] ALL v13b_fast_closedloop_ortho BENCHMARKS COMPLETE!" -f $doneStamp) -ForegroundColor Green
