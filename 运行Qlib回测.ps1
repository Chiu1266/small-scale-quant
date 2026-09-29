$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$Qrun = Join-Path $ProjectRoot ".venv\Scripts\qrun.exe"
$Config = Join-Path $ProjectRoot "config\workflow_lightgbm_alpha158.yaml"

if (-not (Test-Path $Python)) {
    throw "找不到项目 Python 环境：$Python"
}
if (-not (Test-Path $Qrun)) {
    throw "找不到 Qlib 启动程序：$Qrun"
}
if (-not (Test-Path $Config)) {
    throw "找不到回测配置：$Config"
}

$env:MLFLOW_ALLOW_FILE_STORE = "true"
Set-Location $ProjectRoot
Write-Host "正在运行 Qlib LightGBM + Alpha158 回测..." -ForegroundColor Cyan
& $Qrun $Config
if ($LASTEXITCODE -ne 0) {
    throw "Qlib 回测失败，退出代码：$LASTEXITCODE"
}
Write-Host "回测完成。实验记录位于：$ProjectRoot\mlruns" -ForegroundColor Green

