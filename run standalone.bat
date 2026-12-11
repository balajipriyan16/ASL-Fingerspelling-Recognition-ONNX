@echo off
setlocal EnableExtensions
title ASL Fingerspelling - Standalone Desktop App

cd /d "%~dp0"
set "PY_EXE=%~dp0.venv\Scripts\python.exe"
if not exist "%PY_EXE%" (
    echo [ERROR] Virtual environment not found: "%PY_EXE%"
    echo Please double-click setup.bat first to install dependencies.
    echo.
    pause
    exit /b 1
)

set "PYTHONPATH=%~dp0"

echo ============================================================================
echo   ASL Fingerspelling Recognition - Standalone Desktop App
echo ============================================================================
echo Starting native 30 FPS desktop window...
echo.

"%PY_EXE%" -m app.desktop_app
set "ERR=%ERRORLEVEL%"
if not "%ERR%"=="0" (
    echo.
    echo [ERROR] Standalone app exited with code %ERR%.
    pause
    exit /b %ERR%
)
endlocal
