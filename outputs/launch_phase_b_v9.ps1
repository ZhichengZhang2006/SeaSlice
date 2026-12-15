$ErrorActionPreference = "Stop"
$PY = "D:\Anaconda\envs\mmcv\python.exe"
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

Write-Host "================ STAGE B1: v9_omni_scratch UIEB Control (100 ep, bs=12) ================" -ForegroundColor Yellow
$B1 = "outputs\versions\v9_omni_scratch\uieb"
if (!(Test-Path "$B1\DONE.json")) {
    Run-Step "Train v9 scratch on UIEB" @(
        "scripts\train.py",
        "--model", "v9_omni_wavelet_lut",
        "--dataset", "uieb",
        "--epochs", "100",
        "--batch_size", "12",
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
        "--out_dir", $B1
    )
}
if (!(Test-Path "$B1\eval_full.json")) {
    Run-Step "Eval v9 scratch UIEB best.pt" @(
        "scripts\eval.py", "--ckpt", "$B1\best.pt",
        "--paired", "uieb", "lsui", "euvp_s",
        "--unpaired", "u45", "ch60", "euvp_unpaired",
        "--eval_size", "256", "--lpips", "--niqe",
        "--out", "$B1\eval_full.json"
    )
}
if (!(Test-Path "$B1\eval_best_ssim.json")) {
    Run-Step "Eval v9 scratch UIEB best_ssim.pt" @(
        "scripts\eval.py", "--ckpt", "$B1\best_ssim.pt",
        "--paired", "uieb", "lsui", "euvp_s",
        "--unpaired", "u45", "ch60", "euvp_unpaired",
        "--eval_size", "256", "--lpips", "--niqe",
        "--out", "$B1\eval_best_ssim.json"
    )
}
if (!(Test-Path "$B1\eval_unpaired_tta.json")) {
    Run-Step "Eval v9 scratch UIEB best.pt TTA (3 no-ref)" @(
        "scripts\eval.py", "--ckpt", "$B1\best.pt",
        "--paired",
        "--unpaired", "u45", "ch60", "euvp_unpaired",
        "--tta", "--niqe",
        "--out", "$B1\eval_unpaired_tta.json"
    )
}

Write-Host "================ STAGE B2: v9_omni_universal ALL5 Balanced (60 ep, bs=12) ================" -ForegroundColor Yellow
$B2 = "outputs\versions\v9_omni_universal\all5"
if (!(Test-Path "$B2\DONE.json")) {
    Run-Step "Train v9 universal on all5" @(
        "scripts\train.py",
        "--model", "v9_omni_wavelet_lut",
        "--dataset", "all5",
        "--epochs", "60",
        "--batch_size", "12",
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
        "--out_dir", $B2
    )
}
if (!(Test-Path "$B2\eval_full.json")) {
    Run-Step "Eval v9 universal best.pt (all 5 paired + 3 no-ref)" @(
        "scripts\eval.py", "--ckpt", "$B2\best.pt",
        "--paired", "uieb", "lsui", "ufo", "euvp_s", "euvp_d",
        "--unpaired", "u45", "ch60", "euvp_unpaired",
        "--eval_size", "256", "--lpips", "--niqe",
        "--out", "$B2\eval_full.json"
    )
}
if (!(Test-Path "$B2\eval_best_ssim.json")) {
    Run-Step "Eval v9 universal best_ssim.pt (all 5 paired + 3 no-ref)" @(
        "scripts\eval.py", "--ckpt", "$B2\best_ssim.pt",
        "--paired", "uieb", "lsui", "ufo", "euvp_s", "euvp_d",
        "--unpaired", "u45", "ch60", "euvp_unpaired",
        "--eval_size", "256", "--lpips", "--niqe",
        "--out", "$B2\eval_best_ssim.json"
    )
}
if (!(Test-Path "$B2\eval_tta.json")) {
    Run-Step "Eval v9 universal best.pt TTA (all 5 paired + 3 no-ref)" @(
        "scripts\eval.py", "--ckpt", "$B2\best.pt",
        "--paired", "uieb", "lsui", "ufo", "euvp_s", "euvp_d",
        "--unpaired", "u45", "ch60", "euvp_unpaired",
        "--eval_size", "256", "--tta", "--niqe",
        "--out", "$B2\eval_tta.json"
    )
}

Write-Host "================ STAGE B3: v9_omni_specialist Domain Adaptation ================" -ForegroundColor Yellow
$Specs = @(
    @{ ds="lsui";   ep="60"; aug="288"; dp="0.05"; wd="2e-4"; paired=@("lsui","uieb","euvp_s"); unp=@("u45","ch60","euvp_unpaired") },
    @{ ds="ufo";    ep="80"; aug="256"; dp="0.05"; wd="2e-4"; paired=@("ufo");                  unp=@("u45","ch60") },
    @{ ds="uieb";   ep="60"; aug="288"; dp="0.08"; wd="3e-4"; paired=@("uieb","lsui","euvp_s"); unp=@("u45","ch60","euvp_unpaired") },
    @{ ds="euvp_s"; ep="50"; aug="256"; dp="0.05"; wd="2e-4"; paired=@("euvp_s");               unp=@("u45","ch60") },
    @{ ds="euvp_d"; ep="40"; aug="256"; dp="0.05"; wd="2e-4"; paired=@("euvp_d");               unp=@("u45","ch60") }
)

foreach ($Sp in $Specs) {
    $DS = $Sp.ds
    $Out = "outputs\versions\v9_omni_specialist\$DS"
    if (!(Test-Path "$Out\DONE.json")) {
        Run-Step "Adapt v9 specialist on $DS" @(
            "scripts\train.py",
            "--model", "v9_omni_wavelet_lut",
            "--dataset", $DS,
            "--resume", "$B2\best.pt",
            "--epochs", $Sp.ep,
            "--batch_size", "12",
            "--lr", "8e-4",
            "--warmup_epochs", "3",
            "--size", "256",
            "--aug_size", $Sp.aug,
            "--eval_size", "256",
            "--gpu_aug",
            "--amp_dtype", "bf16",
            "--val_every", "10",
            "--val_bs", "16",
            "--drop_path", $Sp.dp,
            "--weight_decay", $Sp.wd,
            "--use_vgg",
            "--vgg_half",
            "--out_dir", $Out
        )
    }
    if (!(Test-Path "$Out\eval_full.json")) {
        $EvalArgs = @("scripts\eval.py", "--ckpt", "$Out\best.pt", "--paired") + $Sp.paired + @("--unpaired") + $Sp.unp + @("--eval_size", "256", "--lpips", "--niqe", "--out", "$Out\eval_full.json")
        Run-Step "Eval v9 specialist $DS best.pt" $EvalArgs
    }
    if ($DS -eq "uieb") {
        if (!(Test-Path "$Out\eval_best_ssim.json")) {
            $EvalSsimArgs = @("scripts\eval.py", "--ckpt", "$Out\best_ssim.pt", "--paired") + $Sp.paired + @("--unpaired") + $Sp.unp + @("--eval_size", "256", "--lpips", "--niqe", "--out", "$Out\eval_best_ssim.json")
            Run-Step "Eval v9 specialist uieb best_ssim.pt" $EvalSsimArgs
        }
        if (!(Test-Path "$Out\eval_unpaired_tta.json")) {
            Run-Step "Eval v9 specialist uieb TTA" @(
                "scripts\eval.py", "--ckpt", "$Out\best.pt",
                "--paired", "--unpaired", "u45", "ch60", "euvp_unpaired",
                "--tta", "--niqe", "--out", "$Out\eval_unpaired_tta.json"
            )
        }
    }
}

Write-Host ("[{0}] ALL PHASE B (B1-B3) RUNS & EVALS COMPLETE!" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss")) -ForegroundColor Green
