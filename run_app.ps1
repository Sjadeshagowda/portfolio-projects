# run_app.ps1
Write-Host "Starting CattleLens AI..." -ForegroundColor Cyan
Write-Host ""

$VenvPath = ".\.venv\Scripts\python.exe"

if (-not (Test-Path $VenvPath)) {
    Write-Host "CRITICAL ERROR: Virtual environment not found at $VenvPath" -ForegroundColor Red
    Write-Host "Please ensure you have set up the environment correctly."
    Read-Host "Press Enter to exit"
    exit 1
}

Write-Host "Checking Environment..." -ForegroundColor Yellow
& $VenvPath -c "import sys; print(f'Python: {sys.executable}'); import torch; print(f'Torch: {torch.__version__}')"

if ($LASTEXITCODE -ne 0) {
    Write-Host ""
    Write-Host "CRITICAL ERROR: Torch not found in the virtual environment!" -ForegroundColor Red
    Write-Host "Please contact support or try reinstalling dependencies."
    Read-Host "Press Enter to exit"
    exit 1
}

Write-Host ""
Write-Host "Running Diagnostic Script..." -ForegroundColor Yellow
& $VenvPath diagnostic.py

if ($LASTEXITCODE -ne 0) {
    Write-Host "Diagnostic script failed." -ForegroundColor Red
    Read-Host "Press Enter to continue anyway..."
}

Write-Host ""
Write-Host "Environment OK. Launching App..." -ForegroundColor Green
& $VenvPath -m streamlit run cattle_yolo_app.py

Read-Host "Press Enter to exit"
