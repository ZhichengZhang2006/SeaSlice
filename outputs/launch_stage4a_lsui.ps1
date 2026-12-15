$Host.UI.RawUI.WindowTitle = "SeaSlice [Stage 4a] UIEB-Base + LSUI Benchmark Suite (6 runs)"
Set-Location "C:\Users\Zhingcheng Zhang\Desktop\SeaSlice"
$py = "D:\Anaconda\envs\mmcv\python.exe"

$runs = @(
    @("1/6 UIEB SeaSlice-Base (pure conv)", "--model seaslice --c 48 --scan_mode none --dataset uieb --epochs 200 --batch_size 16 --lr 2e-3 --seed 42 --out_dir outputs\uieb_seaslice_base_pure"),
    @("2/6 LSUI SeaSlice-Tiny (c=32)",      "--model seaslice --c 32 --scan_mode none --dataset lsui --epochs 100 --batch_size 16 --lr 2e-3 --seed 42 --out_dir outputs\lsui_seaslice_tiny"),
    @("3/6 LSUI SeaSlice-Base (c=48)",      "--model seaslice --c 48 --scan_mode none --dataset lsui --epochs 100 --batch_size 16 --lr 2e-3 --seed 42 --out_dir outputs\lsui_seaslice_base"),
    @("4/6 LSUI Affine (HDRNet-style)",     "--model affine --c 32 --scan_mode none --dataset lsui --epochs 100 --batch_size 16 --lr 2e-3 --seed 42 --out_dir outputs\lsui_affine"),
    @("5/6 LSUI TinyUNet (~33K)",           "--model tiny_unet --dataset lsui --epochs 100 --batch_size 16 --lr 2e-3 --seed 42 --out_dir outputs\lsui_tiny_unet"),
    @("6/6 LSUI ShallowUWnet (~339K)",      "--model shallow_uwnet --dataset lsui --epochs 50 --batch_size 16 --lr 2e-3 --seed 42 --out_dir outputs\lsui_shallow_uwnet")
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
    Write-Host " [Stage 4a] $label" -ForegroundColor Cyan
    Write-Host "============================================================" -ForegroundColor Cyan
    & $py -u scripts\train.py @argStr
    if ($LASTEXITCODE -ne 0) {
        Write-Host "ERROR in $label (exit=$LASTEXITCODE)" -ForegroundColor Red
        Set-Content -Path "outputs\stage4a_DONE.txt" -Value "error=$LASTEXITCODE at $label"
        exit $LASTEXITCODE
    }
}

Set-Content -Path "outputs\stage4a_DONE.txt" -Value "exit=0"
Write-Host ""
Write-Host ">>> Stage 4a ALL 6 RUNS COMPLETE!" -ForegroundColor Green
