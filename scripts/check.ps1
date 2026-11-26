# Local gate: lint, tests, and the rules-only evaluation against the mock cloud.
# Exits non-zero if anything fails, or if an SSN or a card number leaks (whole or in part)
# on the test split. Needs no GPU and no API key. CI runs the same steps.
#
#   powershell -ExecutionPolicy Bypass -File scripts\check.ps1

$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)

# Keep uv's cache inside the project folder instead of a global location.
$env:UV_CACHE_DIR = Join-Path (Get-Location) ".uv-cache"

function Invoke-Step {
    param([string]$Name, [scriptblock]$Command)
    Write-Host ""
    Write-Host "== $Name"
    & $Command
    if ($LASTEXITCODE -ne 0) {
        Write-Host ""
        Write-Host "FAILED: $Name (exit code $LASTEXITCODE)"
        exit $LASTEXITCODE
    }
}

Invoke-Step "ruff check" { uv run ruff check . }
Invoke-Step "ruff format --check" { uv run ruff format --check . }
Invoke-Step "pytest" { uv run pytest }
Invoke-Step "rules-only evaluation and leak gate" {
    uv run airlock-eval --arms rules --gate --out results/check_rules.json
}

Write-Host ""
Write-Host "ALL CHECKS PASSED"
exit 0
