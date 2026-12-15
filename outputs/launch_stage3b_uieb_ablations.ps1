$Host.UI.RawUI.WindowTitle = "SeaSlice [Stage 3b] UIEB Full Ablations & Baselines (11 runs)"
Set-Location "C:\Users\Zhingcheng Zhang\Desktop\SeaSlice"
$py = "D:\Anaconda\envs\mmcv\python.exe"

$runs = @(
    @("1/11  SeaSlice-Base (c=48)",           "--model seaslice --c 48 --dataset uieb --epochs 200 --batch_size 16 --lr 2e-3 --seed 42 --out_dir outputs\uieb_seaslice_base"),
    @("2/11  A1: Affine Grid (HDRNet-style)", "--model affine --c 32 --dataset uieb --epochs 200 --batch_size 16 --lr 2e-3 --seed 42 --out_dir outputs\uieb_a1_affine"),
    @("3/11  A2: Full-T (No Rank-1)",         "--model full_t --c 32 --dataset uieb --epochs 200 --batch_size 16 --lr 2e-3 --seed 42 --out_dir outputs\uieb_a2_full_t"),
    @("4/11  A3: Simplified (beta_B=beta_D)", "--model simplified --c 32 --dataset uieb --epochs 200 --batch_size 16 --lr 2e-3 --seed 42 --out_dir outputs\uieb_a3_simplified"),
    @("5/11  A4a: Scan=mip_asc",              "--model seaslice --c 32 --scan_mode mip_asc --dataset uieb --epochs 200 --batch_size 16 --lr 2e-3 --seed 42 --out_dir outputs\uieb_a4_mip_asc"),
    @("6/11  A4b: Scan=raster",               "--model seaslice --c 32 --scan_mode raster --dataset uieb --epochs 200 --batch_size 16 --lr 2e-3 --seed 42 --out_dir outputs\uieb_a4_raster"),
    @("7/11  A4c: Scan=none",                 "--model seaslice --c 32 --scan_mode none --dataset uieb --epochs 200 --batch_size 16 --lr 2e-3 --seed 42 --out_dir outputs\uieb_a4_none"),
    @("8/11  A5a: No Gain Gate",              "--model seaslice --c 32 --no_gain_gate --dataset uieb --epochs 200 --batch_size 16 --lr 2e-3 --seed 42 --out_dir outputs\uieb_a5_no_gate"),
    @("9/11  A5b: No Residual",               "--model seaslice --c 32 --no_residual --dataset uieb --epochs 200 --batch_size 16 --lr 2e-3 --seed 42 --out_dir outputs\uieb_a5_no_res"),
    @("10/11 B1: TinyUNet (~33K)",            "--model tiny_unet --dataset uieb --epochs 200 --batch_size 16 --lr 2e-3 --seed 42 --out_dir outputs\uieb_b1_tiny_unet"),
    @("11/11 B2: ShallowUWnet (~339K)",       "--model shallow_uwnet --dataset uieb --epochs 200 --batch_size 16 --lr 2e-3 --seed 42 --out_dir outputs\uieb_b2_shallow_uwnet")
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
    Write-Host " [Stage 3b] $label" -ForegroundColor Cyan
    Write-Host "============================================================" -ForegroundColor Cyan
    & $py -u scripts\train.py @argStr
    if ($LASTEXITCODE -ne 0) {
        Write-Host "ERROR in $label (exit=$LASTEXITCODE)" -ForegroundColor Red
        Set-Content -Path "outputs\stage3b_DONE.txt" -Value "error=$LASTEXITCODE at $label"
        exit $LASTEXITCODE
    }
}

Write-Host ""
Write-Host ">>> Running Pilot P2 (SVD rank-1 energy on A2 full_t)..." -ForegroundColor Cyan
& $py -u scripts\pilot_p2_svd.py --ckpt outputs\uieb_a2_full_t\best.pt --datasets uieb lsui --out outputs\pilot_p2_svd.json

Set-Content -Path "outputs\stage3b_DONE.txt" -Value "exit=0"
Write-Host ""
Write-Host ">>> Stage 3b ALL 11 RUNS + PILOT P2 COMPLETE!" -ForegroundColor Green
