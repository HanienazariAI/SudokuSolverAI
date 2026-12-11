# Dot-source this file in the current PowerShell session. No global Windows settings change.
$migrationProject = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\..'))
Set-Location -LiteralPath $migrationProject
$env:TEMP = Join-Path $migrationProject '.venv\runtime-temp'
$env:TMP = $env:TEMP
$env:PIP_CACHE_DIR = Join-Path $migrationProject '.venv\pip-cache'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:EASYOCR_MODULE_PATH = Join-Path $migrationProject 'artifacts\stage5b\easyocr-runtime'
$env:TORCH_HOME = Join-Path $migrationProject 'artifacts\migration\runtime-cache\torch'
$env:SUDOKU_STAGE5D_FONT_ROOT = Join-Path $migrationProject '.venv\font-audit-resources\stage5d1'
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
Write-Output "Active SudokuVision project: $migrationProject"
