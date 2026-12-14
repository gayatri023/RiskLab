# Windows PowerShell equivalent of run_all.sh.
# Run from the repository root: .\experiments\run_all.ps1
$ErrorActionPreference = 'Stop'

$ExperimentsDir = $PSScriptRoot
$RepoRoot = Split-Path -Parent $ExperimentsDir
$Python = Join-Path $RepoRoot '.venv\Scripts\python.exe'

if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    throw "Project virtual-environment Python was not found at '$Python'. Create .venv and run: python -m pip install -e '.[dev]'"
}

function Invoke-Experiment {
    param(
        [Parameter(Mandatory = $true)]
        [string] $Script,
        [string[]] $Arguments = @()
    )

    $ScriptPath = Join-Path $ExperimentsDir $Script
    if (-not (Test-Path -LiteralPath $ScriptPath -PathType Leaf)) {
        throw "Experiment script not found: '$ScriptPath'"
    }

    Write-Host "`n=== $Script ===" -ForegroundColor Cyan
    & $Python $ScriptPath @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Experiment '$Script' failed with exit code $LASTEXITCODE. Remaining experiments were not run."
    }
}

# Same sequence and arguments as experiments/run_all.sh.
Invoke-Experiment -Script 'fig_mechanisms.py'
Invoke-Experiment -Script 'run_sensitivity.py'
Invoke-Experiment -Script 'run_recovery.py' -Arguments @('--k', '10', '--noise', '0.0', '--tag', 'clean', '--particles', '40', '--pops', '4', '--cap', '1000')
Invoke-Experiment -Script 'run_recovery.py' -Arguments @('--k', '5', '--noise', '0.05', '--tag', 'noisy', '--particles', '40', '--pops', '4', '--cap', '1000')
Invoke-Experiment -Script 'analyze_recovery.py'
Invoke-Experiment -Script 'run_profile_identifiability.py'
Invoke-Experiment -Script 'run_model_comparison.py'

Write-Host "`nAll experiments completed successfully." -ForegroundColor Green
