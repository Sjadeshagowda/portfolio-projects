@echo off
echo Starting CattleLens AI...
echo.
echo Checking Environment...
.\.venv\Scripts\python.exe -c "import sys; print(f'Python: {sys.executable}'); import torch; print(f'Torch: {torch.__version__}')"
if %errorlevel% neq 0 (
    echo.
    echo CRITICAL ERROR: Torch not found in the virtual environment!
    echo Please contact support.
    pause
    exit /b
)

echo.
echo Running Diagnostic Script...
.\.venv\Scripts\python.exe diagnostic.py
if %errorlevel% neq 0 (
    echo Diagnostic script failed.
    pause
)

echo.
echo Environment OK. Launching App...
.\.venv\Scripts\python.exe -m streamlit run cattle_yolo_app.py
pause
