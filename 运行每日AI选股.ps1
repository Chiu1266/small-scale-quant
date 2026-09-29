$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$Program = Join-Path $ProjectRoot "daily_selector.py"
$Reports = Join-Path $ProjectRoot "daily_reports"

if (-not (Test-Path $Python)) {
    throw "Project Python was not found: $Python"
}
if (-not (Test-Path $Program)) {
    throw "Daily selector was not found: $Program"
}

Set-Location $ProjectRoot
Write-Host "Running V4: model ensemble, news risk overlay, and next-session conditional zones..." -ForegroundColor Cyan
& $Python $Program
if ($LASTEXITCODE -ne 0) {
    throw "Daily selector failed with exit code: $LASTEXITCODE"
}
Write-Host "Done. Reports: $ProjectRoot\daily_reports" -ForegroundColor Green
Start-Process explorer.exe $Reports
