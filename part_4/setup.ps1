# One-time setup on Windows (PowerShell): makes .\env with the exact pinned packages and checks it.
#
#   powershell -ExecutionPolicy Bypass -File setup.ps1          install + check
#   powershell -ExecutionPolicy Bypass -File setup.ps1 -Test    also run examples\ and compare with examples\expected\
#
# Needs Python 3.10 or 3.11 (python.org installer or "winget install Python.Python.3.10") and git.
param([switch]$Test)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$env:PYTHONNOUSERSITE = "1"; $env:PYTHONUTF8 = "1"

$py = $null
foreach ($v in @("3.10", "3.11")) {
    try { & py "-$v" -c "import sys" 2>$null; if ($LASTEXITCODE -eq 0) { $py = @("py", "-$v"); break } } catch {}
}
if (-not $py) { Write-Error "Python 3.10 or 3.11 not found (install it, then rerun)"; exit 1 }
if (-not (Get-Command git -ErrorAction SilentlyContinue)) { Write-Error "git is needed (UTMOSv2 is installed from GitHub)"; exit 1 }

if (-not (Test-Path env\Scripts\python.exe)) { & $py[0] $py[1] -m venv env }
$envpy = "env\Scripts\python.exe"
& $envpy -m pip install --upgrade "pip==24.2"
& $envpy -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { exit 1 }
& $envpy scripts\check_setup.py

if ($Test) {
    & $envpy evaluate.py --manifest examples\manifest.csv --out results\examples\scores_indicjudge.csv --evaluator indicjudge
    & $envpy evaluate.py --manifest examples\manifest.csv --out results\examples\scores_baseline.csv --evaluator baseline
    & $envpy scripts\compare_scores.py results\examples\scores_indicjudge.csv examples\expected\scores_indicjudge.csv
    & $envpy scripts\compare_scores.py results\examples\scores_baseline.csv examples\expected\scores_baseline.csv
}
