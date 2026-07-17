# Start Image Detection Pipeline Server
# PowerShell script for Windows

Write-Host ""
Write-Host "======================================" -ForegroundColor Cyan
Write-Host "Image Detection Pipeline Server" -ForegroundColor Cyan
Write-Host "======================================" -ForegroundColor Cyan
Write-Host ""

# Check if conda is available
$condaCmd = Get-Command conda -ErrorAction SilentlyContinue
if (-not $condaCmd) {
    Write-Host "Error: Conda not found in PATH" -ForegroundColor Red
    Write-Host "Please install Anaconda or make sure conda is in your PATH" -ForegroundColor Red
    Read-Host "Press Enter to exit"
    exit 1
}

Write-Host "Activating Kavida environment..." -ForegroundColor Yellow

# Initialize conda for PowerShell
conda init powershell | Out-Null

# Activate the environment
conda activate kavida

if ($LASTEXITCODE -ne 0) {
    Write-Host "Error: Could not activate Kavida environment" -ForegroundColor Red
    Write-Host "Make sure the environment exists: conda env list" -ForegroundColor Red
    Read-Host "Press Enter to exit"
    exit 1
}

Write-Host ""
Write-Host "Running setup verification..." -ForegroundColor Yellow
python setup_check.py

Write-Host ""
Write-Host "Starting Flask server..." -ForegroundColor Yellow
Write-Host ""
Write-Host "Server will be available at: http://localhost:5000" -ForegroundColor Green
Write-Host "Press Ctrl+C to stop the server" -ForegroundColor Yellow
Write-Host ""

python app.py

Read-Host "Press Enter to exit"
