$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
Push-Location $RepoRoot

try {
    $Py = if ($env:PYTHON) { $env:PYTHON } else { "python" }
    $SmokeDir = if ($env:SMOKE_DIR) { $env:SMOKE_DIR } else { Join-Path ([System.IO.Path]::GetTempPath()) "smoke_test_run" }

    if (Test-Path $SmokeDir) {
        Remove-Item -Recurse -Force $SmokeDir
    }
    New-Item -ItemType Directory -Force -Path $SmokeDir | Out-Null

    Write-Host "[1/3] Running CPU smoke test (configs/exp_001.yaml, --max_steps 2)..."
    & $Py scripts/train.py --config configs/exp_001.yaml --out_dir (Join-Path $SmokeDir "exp_001") --max_steps 2 --device cpu
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    Write-Host "[2/3] Running LIBERO-128 replay smoke test (configs/exp_002_libero_replay.yaml, --max_steps 2)..."
    & $Py scripts/train.py --config configs/exp_002_libero_replay.yaml --out_dir (Join-Path $SmokeDir "exp_002") --max_steps 2 --device cpu
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    Write-Host "[3/3] Running mathematical & Tobit-GP unit tests..."
    & $Py scripts/train.py --config configs/exp_001.yaml --out_dir (Join-Path $SmokeDir "unit_tests") --task unit_tests --device cpu
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    Write-Host "Verifying standardized output contract..."
    foreach ($sub in @("exp_001", "exp_002", "unit_tests")) {
        $dir = Join-Path $SmokeDir $sub
        foreach ($fname in @("config.yaml", "meta.json", "train.log", "metrics.json")) {
            $path = Join-Path $dir $fname
            if (-not (Test-Path $path) -or (Get-Item $path).Length -eq 0) {
                throw "Missing or empty artifact: $path"
            }
        }
        $meta = Get-Content (Join-Path $dir "meta.json") -Raw | ConvertFrom-Json
        $metrics = Get-Content (Join-Path $dir "metrics.json") -Raw | ConvertFrom-Json
        if ($meta.status -ne "completed") { throw "meta.json status not completed in $dir" }
        if ($metrics.status -ne "completed") { throw "metrics.json status not completed in $dir" }
        Write-Host "  OK ${sub}: task=$($metrics.task) elapsed=$($metrics.elapsed_seconds)s primary=$($metrics.best_val_metric)"
    }

    Write-Host "ALL SMOKE CHECKS PASSED ($SmokeDir)."
}
finally {
    Pop-Location
}
