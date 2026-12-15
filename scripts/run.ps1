param(
    [ValidateSet('test', 'smoke', 'doctor')]
    [string]$Task = 'test'
)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$env:PYTHONPATH = Join-Path $projectRoot 'src'
$projectPython = Join-Path $projectRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $projectPython)) {
    throw 'Complete the Python environment setup in README.md first.'
}
switch ($Task) {
    'test' { & $projectPython -m unittest discover -s (Join-Path $projectRoot 'tests') -v }
    'doctor' { & $projectPython -m sg_recover.cli doctor }
    'smoke' {
        $runPath = Join-Path $projectRoot ('runs\synthetic-' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
        & $projectPython -m sg_recover.cli smoke --output $runPath --seeds 5
    }
}
if ($LASTEXITCODE -ne 0) { throw "Command failed: $LASTEXITCODE" }
