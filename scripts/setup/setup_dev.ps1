# Phase 0 Native Development Environment Setup (PowerShell)
$ErrorActionPreference = "Stop"

Write-Host "Checking required native tools..."
foreach ($cmd in @("python", "node", "npm", "git")) {
    if (-not (Get-Command $cmd -ErrorAction SilentlyContinue)) {
        throw "Required tool '$cmd' was not found in PATH."
    }
}

Write-Host "Setting up Python virtual environment..."
if (-not (Test-Path ".venv")) {
    python -m venv .venv
}

.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt -r requirements-dev.txt

Write-Host "Installing frontend dependencies..."
Push-Location frontend
try {
    npm install
}
finally {
    Pop-Location
}

Write-Host "Native setup complete. Copy .env.example to .env if you have not already."
