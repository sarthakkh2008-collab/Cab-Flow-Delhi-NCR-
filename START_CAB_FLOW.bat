@echo off
setlocal
set "PROJECT_DIR=%~dp0"
cd /d "%PROJECT_DIR%"
title CAB FLOW - Setup and Launch

echo ======================================================
echo            CAB FLOW - DELHI NCR
echo      Project setup and local launcher
echo ======================================================
echo.

REM Prefer Python 3.12. Python 3.15 currently lacks compatible wheels for
REM some pinned project dependencies, which causes source-build errors.
where py >nul 2>nul
if %errorlevel%==0 (
    py -3.12 --version >nul 2>nul
    if not errorlevel 1 (
        set "PY=py -3.12"
        goto python_found
    )
)

where python >nul 2>nul
if errorlevel 1 goto no_python
python --version 2>nul | findstr /R "Python 3\.12" >nul
if not errorlevel 1 (
    set "PY=python"
    goto python_found
)

echo Python 3.12 was not found.
echo.
echo Please install Python 3.12 (64-bit) from:
echo https://www.python.org/downloads/release/python-31210/
echo During setup, tick "Add Python to PATH".
echo Then run this file again.
pause
exit /b 1

:python_found
%PY% --version
echo.

REM Recreate virtual environment if it was created with another Python version.
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" --version 2>nul | findstr /R "Python 3\.12" >nul
    if errorlevel 1 (
        echo Removing incompatible existing virtual environment...
        rmdir /s /q ".venv"
    )
)

if not exist ".venv\Scripts\python.exe" (
    echo [1/3] Creating virtual environment with Python 3.12...
    %PY% -m venv .venv
    if errorlevel 1 goto error
)

echo [2/3] Installing project dependencies...
".venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 goto error
".venv\Scripts\python.exe" -m pip install --only-binary=:all: -r requirements.txt
if errorlevel 1 goto error

echo [3/3] Starting Cab Flow...
start "CAB FLOW - ML API" /D "%PROJECT_DIR%" "%PROJECT_DIR%.venv\Scripts\python.exe" "%PROJECT_DIR%api_server.py"
timeout /t 3 /nobreak >nul
start "CAB FLOW - WEBSITE" /D "%PROJECT_DIR%" "%PROJECT_DIR%.venv\Scripts\python.exe" -m streamlit run "%PROJECT_DIR%app.py" --server.port 8501 --server.headless true
timeout /t 5 /nobreak >nul
start "" http://localhost:8501

echo.
echo Website: http://localhost:8501
echo API health: http://localhost:8000/api/health
echo Keep both console windows open while using the website.
echo Close those windows to stop the app.
echo.
pause
exit /b 0

:no_python
echo Python was not found. Install Python 3.12 (64-bit):
echo https://www.python.org/downloads/release/python-31210/
echo During installation, tick Add Python to PATH.
pause
exit /b 1

:error
echo.
echo Setup failed. Check your internet connection and try again.
echo This launcher uses Python 3.12 and binary wheels to avoid compiler errors.
pause
exit /b 1
