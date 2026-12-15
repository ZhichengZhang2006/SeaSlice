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

function Run-ModelSuite {
    param(
        [string]$ModelName,
        [string]$VersionRoot,
        [array]$Jobs
    )
    foreach ($J in $Jobs) {
        $DS = $J.ds
        $Out = "$VersionRoot\$DS"
        if (!(Test-Path "$Out\DONE.json")) {
            Run-Step "Train $ModelName on $DS ($($J.ep) ep, bs=12)" @(
                "scripts\train.py",
                "--model", $ModelName,
                "--dataset", $DS,
                "--epochs", $J.ep,
                "--batch_size", "12",
                "--lr", "1.5e-3",
                "--size", "256",
                "--aug_size", $J.aug,
                "--eval_size", "256",
                "--gpu_aug",
                "--amp_dtype", "bf16",
                "--val_every", "10",
                "--val_bs", "16",
                "--drop_path", $J.dp,
                "--weight_decay", $J.wd,
                "--use_vgg",
                "--vgg_half",
                "--out_dir", $Out
            )
        }
        if (!(Test-Path "$Out\eval_full.json")) {
            $EvalArgs = @("scripts\eval.py", "--ckpt", "$Out\best.pt", "--paired") + $J.paired + @("--unpaired") + $J.unp + @("--eval_size", "256", "--lpips", "--niqe", "--out", "$Out\eval_full.json")
            Run-Step "Eval $ModelName $DS best.pt" $EvalArgs
        }
        if ($DS -eq "uieb") {
            if (!(Test-Path "$Out\eval_best_ssim.json")) {
                $EvalSsim = @("scripts\eval.py", "--ckpt", "$Out\best_ssim.pt", "--paired") + $J.paired + @("--unpaired") + $J.unp + @("--eval_size", "256", "--lpips", "--niqe", "--out", "$Out\eval_best_ssim.json")
                Run-Step "Eval $ModelName uieb best_ssim.pt" $EvalSsim
            }
            if (!(Test-Path "$Out\eval_unpaired_tta.json")) {
                Run-Step "Eval $ModelName uieb best.pt TTA (3 no-ref)" @(
                    "scripts\eval.py", "--ckpt", "$Out\best.pt",
                    "--paired", "--unpaired", "u45", "ch60", "euvp_unpaired",
                    "--tta", "--niqe", "--out", "$Out\eval_unpaired_tta.json"
                )
            }
        }
    }
}

Write-Host "================ WAVE A: v10_recurrent_unshuffle (All 5 Single Datasets) ================" -ForegroundColor Yellow
$JobsV10 = @(
    @{ ds="uieb";   ep="140"; aug="288"; dp="0.08"; wd="3e-4"; paired=@("uieb","lsui","euvp_s"); unp=@("u45","ch60","euvp_unpaired") },
    @{ ds="ufo";    ep="140"; aug="256"; dp="0.05"; wd="2e-4"; paired=@("ufo");                  unp=@("u45","ch60") },
    @{ ds="lsui";   ep="100"; aug="288"; dp="0.05"; wd="2e-4"; paired=@("lsui","uieb","euvp_s"); unp=@("u45","ch60","euvp_unpaired") },
    @{ ds="euvp_s"; ep="100"; aug="256"; dp="0.05"; wd="2e-4"; paired=@("euvp_s");               unp=@("u45","ch60") },
    @{ ds="euvp_d"; ep="60";  aug="256"; dp="0.05"; wd="2e-4"; paired=@("euvp_d");               unp=@("u45","ch60") }
)
Run-ModelSuite -ModelName "v10_recurrent_unshuffle" -VersionRoot "outputs\versions\v10_recurrent_unshuffle" -Jobs $JobsV10

Write-Host "================ WAVE B: v9_omni_wavelet_lut (Remaining 4 Single Datasets) ================" -ForegroundColor Yellow
$JobsV9 = @(
    @{ ds="ufo";    ep="140"; aug="256"; dp="0.05"; wd="2e-4"; paired=@("ufo");                  unp=@("u45","ch60") },
    @{ ds="lsui";   ep="100"; aug="288"; dp="0.05"; wd="2e-4"; paired=@("lsui","uieb","euvp_s"); unp=@("u45","ch60","euvp_unpaired") },
    @{ ds="euvp_s"; ep="100"; aug="256"; dp="0.05"; wd="2e-4"; paired=@("euvp_s");               unp=@("u45","ch60") },
    @{ ds="euvp_d"; ep="60";  aug="256"; dp="0.05"; wd="2e-4"; paired=@("euvp_d");               unp=@("u45","ch60") }
)
Run-ModelSuite -ModelName "v9_omni_wavelet_lut" -VersionRoot "outputs\versions\v9_omni_scratch" -Jobs $JobsV9

Write-Host ("[{0}] ALL STRICT SINGLE-DATASET WAVE A (v10) & WAVE B (v9) COMPLETE!" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss")) -ForegroundColor Green
