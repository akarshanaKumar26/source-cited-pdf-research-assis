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

Write-Host "=== 2. Backend Lint & Tests ==="
.\.venv\Scripts\python.exe -m ruff check backend
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
.\.venv\Scripts\python.exe -m pytest backend/tests -v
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

Write-Host "=== 4. Optional Native PostgreSQL Check ==="
$pgReady = Get-Command pg_isready -ErrorAction SilentlyContinue
if ($pgReady) {
    Write-Host "pg_isready found; checking local PostgreSQL availability..."
    pg_isready -h 127.0.0.1 -p 5432
    if ($LASTEXITCODE -ne 0) {
        Write-Host "PostgreSQL is not accepting connections on 127.0.0.1:5432 (deferred for Phase 0)."
    }
}
else {
    Write-Host "PostgreSQL client tools not installed; database connectivity check deferred (not required for Phase 0)."
}

Write-Host "=== Phase 0 Native Validation Passed ==="
