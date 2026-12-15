# Phase 0 Validation Script (PowerShell)
$ErrorActionPreference = "Stop"

Write-Host "=== 1. Backend Lint & Tests ==="
.\.venv\Scripts\python.exe -m ruff check backend
.\.venv\Scripts\python.exe -m pytest backend/tests -v

Write-Host "=== 2. Frontend Type Check & Production Build ==="
Push-Location frontend
npx tsc --noEmit
npm run lint
npm run build
Pop-Location

Write-Host "=== Phase 0 Validation Passed ==="
