$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$target = Join-Path $projectRoot 'vendor\FAIL-Detect'
$revision = 'b758e55f7c0c988188f2e4876ffc03ae8a3c30ed'
if (Test-Path -LiteralPath $target) {
    throw 'vendor/FAIL-Detect already exists. Verify or move it first; it was not overwritten.'
}
git clone https://github.com/CXU-TRI/FAIL-Detect.git $target
if ($LASTEXITCODE -ne 0) { throw 'Could not download the official source.' }
git -C $target checkout --detach $revision
if ($LASTEXITCODE -ne 0) { throw 'Could not pin the official source revision.' }
git -C $target rev-parse HEAD
