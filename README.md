# CattleLens AI

## How to Run

### Option 1: PowerShell (Recommended)
1.  Right-click `run_app.ps1` and select "Run with PowerShell".
2.  Or open a terminal and run:
    ```powershell
    .\run_app.ps1
    ```

### Option 2: Batch Script
1.  Double-click `run_app.bat`.

## Troubleshooting

If you see `ModuleNotFoundError: No module named 'torch'`:
1.  Ensure the `.venv` folder exists.
2.  Try running `pip install -r requirements.txt` inside the virtual environment.
