$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$Program = Join-Path $ProjectRoot "refresh_preopen_plan.py"
$Reports = Join-Path $ProjectRoot "daily_reports"

Set-Location $ProjectRoot
Write-Host "Refreshing overnight news and conditional entry zones without retraining..." -ForegroundColor Cyan
& $Python $Program
if ($LASTEXITCODE -ne 0) {
    throw "Pre-open refresh failed with exit code: $LASTEXITCODE"
}
Write-Host "Done. Opening reports: $Reports" -ForegroundColor Green
Start-Process explorer.exe $Reports
