# Phase 0 Native Validation Script (PowerShell)
$ErrorActionPreference = "Stop"

Write-Host "=== 1. Native Toolchain Check ==="
foreach ($cmd in @("python", "node", "npm", "git")) {
    $found = Get-Command $cmd -ErrorAction SilentlyContinue
    if (-not $found) {
        throw "Required tool '$cmd' was not found in PATH."
    }
}
if (-not (Test-Path ".venv\Scripts\python.exe")) {
    throw "Python virtual environment '.venv' not found. Run scripts/setup/setup_dev.ps1 first."
}

Write-Host "=== 2. Backend & Contract Lint & Tests ==="
.\.venv\Scripts\python.exe -m ruff check backend tests/integration
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
.\.venv\Scripts\python.exe -m pytest -v
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "=== 3. Frontend Type Check, Lint & Production Build ==="
Push-Location frontend
try {
    npx tsc --noEmit
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    npm run lint
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    npm run build
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
finally {
    Pop-Location
}

Write-Host "=== 4. Cloud Database Check ==="
Write-Host "Native PostgreSQL is not a mandatory development prerequisite; hosted Supabase validation is deferred until Phase 8 cloud integration."

Write-Host "=== Phase 0 Native Validation Passed ==="
