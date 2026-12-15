# Phase 0 Development Environment Setup (PowerShell)
$ErrorActionPreference = "Stop"

Write-Host "Setting up Python virtual environment..."
if (-not (Test-Path ".venv")) {
    python -m venv .venv
}

.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt -r requirements-dev.txt

Write-Host "Installing frontend dependencies..."
Push-Location frontend
npm install
Pop-Location

Write-Host "Setup complete. Copy .env.example to .env if you have not already."
