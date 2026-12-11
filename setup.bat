@echo off
setlocal EnableExtensions
title ASL Fingerspelling - One-Time Setup

cd /d "%~dp0"
echo ============================================================================
echo   ASL Fingerspelling Recognition System - One-Time Project Setup
echo ============================================================================
echo Project folder: "%~dp0"
echo.

set "PY_EXE=%~dp0.venv\Scripts\python.exe"
if exist "%PY_EXE%" (
    echo [1/4] Existing .venv found. Checking Python runtime...
    goto :install_deps
)

echo [1/4] Locating Python 3.11 or 3.12 ^(required for MediaPipe + ONNX Runtime^)...
set "SYS_PY="
set "USE_UV=0"

py -3.12 -c "import sys" >nul 2>&1
if "%ERRORLEVEL%"=="0" (
    for /f "delims=" %%i in ('py -3.12 -c "import sys; print(sys.executable)"') do set "SYS_PY=%%i"
    goto :create_venv
)

py -3.11 -c "import sys" >nul 2>&1
if "%ERRORLEVEL%"=="0" (
    for /f "delims=" %%i in ('py -3.11 -c "import sys; print(sys.executable)"') do set "SYS_PY=%%i"
    goto :create_venv
)

python -c "import sys; raise SystemExit(0 if (3,11)<=sys.version_info[:2]<(3,13) else 1)" >nul 2>&1
if "%ERRORLEVEL%"=="0" (
    for /f "delims=" %%i in ('python -c "import sys; print(sys.executable)"') do set "SYS_PY=%%i"
    goto :create_venv
)

uv --version >nul 2>&1
if "%ERRORLEVEL%"=="0" (
    set "USE_UV=1"
    goto :create_venv
)

echo [ERROR] Python 3.11 or 3.12 was not found on this PC.
echo.
echo Fix:
echo   1. Install Python 3.12 ^(64-bit^) from https://www.python.org/downloads/release/python-3129/
echo      OR run in PowerShell:  winget install -e --id Python.Python.3.12
echo   2. Make sure "Add Python to PATH" is checked during install.
echo   3. Re-run setup.bat.
echo.
pause
exit /b 1

:create_venv
echo Creating virtual environment in ".venv"...
if "%USE_UV%"=="1" (
    uv python install 3.12
    uv venv "%~dp0.venv" --python 3.12 --seed
) else (
    "%SYS_PY%" -m venv "%~dp0.venv"
)
if errorlevel 1 (
    echo [ERROR] Failed to create virtual environment in "%~dp0.venv".
    pause
    exit /b 1
)

:install_deps
echo.
echo [2/4] Installing runtime packages ^(requirements-runtime.txt^)...
"%PY_EXE%" -m pip install --upgrade pip >nul 2>&1
"%PY_EXE%" -m pip install -r "%~dp0requirements-runtime.txt"
if errorlevel 1 (
    echo [ERROR] Failed to install packages from requirements-runtime.txt.
    echo Ensure internet access is available for first-time package installation.
    pause
    exit /b 1
)

echo.
echo [3/4] Configuring Streamlit defaults...
if not exist "%USERPROFILE%\.streamlit\credentials.toml" (
    if not exist "%USERPROFILE%\.streamlit" mkdir "%USERPROFILE%\.streamlit" >nul 2>&1
    > "%USERPROFILE%\.streamlit\credentials.toml" (
        echo [general]
        echo email = ""
    )
)

echo.
echo [4/4] Verifying packages, MediaPipe Hand Landmarker, and ONNX models...
set "PYTHONPATH=%~dp0"
"%PY_EXE%" -c "import cv2, mediapipe, onnxruntime, streamlit, symspellpy, rapidfuzz, pyttsx3, pydantic; from pathlib import Path; from app.services.model_manager import validate_and_load_model_assets; a = validate_and_load_model_assets(Path('models'), runtime_feature_config_path=Path('configs/feature_config.json')); print(f'Verified Models v{a.model_version} (features v{a.feature_pipeline_version}) | ORT {onnxruntime.__version__}')"
if errorlevel 1 (
    echo [ERROR] Runtime or model verification failed. Read the message above.
    pause
    exit /b 1
)

echo.
echo ============================================================================
echo   [SUCCESS] Setup complete! You can now launch the project using:
echo     - run standalone.bat   ^(Recommended: 30 FPS Native Desktop App^)
echo     - run app.bat          ^(Streamlit Web App in browser^)
echo ============================================================================
echo.
pause
exit /b 0
