param([string]$Python = 'python')
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$localPython = Join-Path $projectRoot '.venv\Scripts\python.exe'
if (Test-Path -LiteralPath $localPython) {
    Write-Output 'The local environment already exists. Verify it with scripts/run.ps1 test.'
    exit 0
}
& $Python -m venv (Join-Path $projectRoot '.venv')
if ($LASTEXITCODE -ne 0) { throw 'Could not create the Python environment.' }
& $localPython -m pip install -e $projectRoot
if ($LASTEXITCODE -ne 0) { throw 'Could not install the core dependencies.' }
Write-Output 'Core environment ready. This setup does not include MuJoCo or trained models.'
