@echo off
setlocal EnableExtensions
title ASL Fingerspelling - Web App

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
set "STREAMLIT_BROWSER_GATHER_USAGE_STATS=false"

if not exist "%USERPROFILE%\.streamlit\credentials.toml" (
    if not exist "%USERPROFILE%\.streamlit" mkdir "%USERPROFILE%\.streamlit" >nul 2>&1
    > "%USERPROFILE%\.streamlit\credentials.toml" (
        echo [general]
        echo email = ""
    )
)

echo ============================================================================
echo   ASL Fingerspelling Recognition - Streamlit Web App
echo ============================================================================
echo Starting server at http://127.0.0.1:8501 ...
echo Keep this window open while using the browser tab ^(Ctrl+C to stop^).
echo.

"%PY_EXE%" -m streamlit run "%~dp0app\streamlit_app.py" --server.headless false --server.address 127.0.0.1 --server.port 8501 --server.fileWatcherType none --browser.gatherUsageStats false
set "ERR=%ERRORLEVEL%"
if not "%ERR%"=="0" (
    echo.
    echo [ERROR] Web app exited with code %ERR%.
    pause
    exit /b %ERR%
)
endlocal
