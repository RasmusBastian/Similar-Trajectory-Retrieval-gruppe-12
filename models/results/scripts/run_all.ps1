# Re-run every measurement and rebuild robustness.csv, efficiency.csv and RESULTS.md.
# Needs the database running (docker compose up -d db) with the team's dump restored.
#
#   powershell -ExecutionPolicy Bypass -File models\results\scripts\run_all.ps1 [-CudaPython <python.exe>]
#
# -CudaPython: a Python with a CUDA build of PyTorch 2.1.1 and the project's requirements (the project .venv
# has the CPU build). Without it the GPU runs are skipped.
param(
    [string]$Python = "$PSScriptRoot\..\..\..\.venv\Scripts\python.exe",
    [string]$CudaPython = ""
)
$ErrorActionPreference = "Stop"
$env:PYTHONWARNINGS = "ignore"
Set-Location $PSScriptRoot
$models = @("TrajCL", "TSMini", "ConvTraj")

Remove-Item -Force -ErrorAction SilentlyContinue ..\parts\embedding_check.csv
foreach ($m in $models) { & $Python check_embeddings.py --model $m; if (-not $?) { exit 1 } }
foreach ($m in $models) { & $Python robustness.py --model $m; if (-not $?) { exit 1 } }
foreach ($m in $models) { & $Python efficiency.py --model $m --device cpu; if (-not $?) { exit 1 } }
if ($CudaPython -ne "") {
    foreach ($m in $models) { & $CudaPython efficiency.py --model $m --device cuda:0; if (-not $?) { exit 1 } }
}
& $Python efficiency.py --baseline; if (-not $?) { exit 1 }
& $Python make_report.py
