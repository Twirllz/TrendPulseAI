@echo off
setlocal
cd /d "%~dp0"

echo ==================================================
echo   TrendPulse AI v4 - Competition Launcher
echo ==================================================

where python >nul 2>&1
if errorlevel 1 goto :python_missing

if not exist ".venv\Scripts\python.exe" (
    echo [1/4] Creating virtual environment...
    python -m venv .venv
    if errorlevel 1 goto :fail
) else (
    echo [1/4] Virtual environment ready.
)

call ".venv\Scripts\activate.bat"

python -c "import sys; assert sys.version_info >= (3,10) and sys.version_info < (3,14)" >nul 2>&1
if errorlevel 1 (
    echo WARNING: Python 3.11 or 3.12 is recommended for the smoothest setup.
)

echo [2/4] Checking core dependencies...
python -c "import streamlit, plotly, pandas, numpy, sklearn, joblib, xgboost, shap" >nul 2>&1
if errorlevel 1 (
    echo Installing core dependencies...
    python -m pip install --upgrade pip
    python -m pip install -r requirements.txt
    if errorlevel 1 goto :fail
)

echo [3/4] Checking optional GRU dependency...
python -c "import torch" >nul 2>&1
if errorlevel 1 (
    echo PyTorch is not installed. Attempting to enable the GRU temporal signal...
    python -m pip install -r requirements-deep.txt
    if errorlevel 1 (
        echo WARNING: PyTorch installation failed. The dashboard will still run with the tabular ensemble.
        echo          Install later with: python -m pip install -r requirements-deep.txt
    )
) else (
    echo GRU temporal support ready.
)

echo [4/4] Starting Streamlit...
python -m streamlit run app.py
if errorlevel 1 goto :fail
exit /b 0

:python_missing
echo Python was not found in PATH.
echo Install Python 3.11 or 3.12, enable "Add Python to PATH", then run this file again.
pause
exit /b 1

:fail
echo.
echo Startup failed.
echo Try these commands from this folder:
echo   python -m venv .venv
echo   .venv\Scripts\activate
echo   python -m pip install -r requirements-deep.txt
echo   python -m streamlit run app.py
pause
exit /b 1
