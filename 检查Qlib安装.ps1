$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$DataPath = Join-Path $ProjectRoot "data\cn_data"

Set-Location $ProjectRoot
& $Python -c "import qlib, lightgbm; from qlib.data import D; from qlib.config import REG_CN; qlib.init(provider_uri=r'$DataPath', region=REG_CN); d=D.features(['SH000300'], ['`$close'], start_time='2020-07-01', end_time='2020-07-10'); print('Qlib:', qlib.__version__); print('LightGBM:', lightgbm.__version__); print('Rows:', len(d)); print(d.tail())"
if ($LASTEXITCODE -ne 0) {
    throw "安装检查失败，退出代码：$LASTEXITCODE"
}

