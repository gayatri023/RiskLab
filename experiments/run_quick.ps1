# Windows equivalent of `make quick`.
# Run from the repository root: .\experiments\run_quick.ps1
$ErrorActionPreference = 'Stop'
$RepoRoot = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $RepoRoot '.venv\Scripts\python.exe'
$ScriptPath = Join-Path $PSScriptRoot 'run_sensitivity.py'

if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    throw "Project virtual-environment Python was not found at '$Python'. Create .venv and install the project first."
}
if (-not (Test-Path -LiteralPath $ScriptPath -PathType Leaf)) {
    throw "Experiment script not found: '$ScriptPath'"
}

& $Python $ScriptPath
if ($LASTEXITCODE -ne 0) {
    throw "Quick experiment failed with exit code $LASTEXITCODE."
}
