
@echo off
setlocal enabledelayedexpansion

REM Paths
set "ROOT=%~dp0"
set "LOGDIR=G:\HuggingFace\HF_Agent_Package\Logs"
if not exist "%LOGDIR%" mkdir "%LOGDIR%"
set "LOG=%LOGDIR%\setup_drop11.log"

echo [%date% %time%] Starting setup > "%LOG%"
cd /d "%ROOT%"
echo [%date% %time%] Python: >nul 2>&1 python --version >> "%LOG%"
if errorlevel 1 (
  echo Python not found. Please install Python 3.11+ and retry. >> "%LOG%"
  echo Python not found. Please install Python 3.11+ and retry.
  exit /b 1
)

if not exist env (
  echo [%date% %time%] Creating venv... >> "%LOG%"
  py -3 -m venv env >> "%LOG%" 2>&1 || python -m venv env >> "%LOG%" 2>&1
)

call env\Scripts\activate
echo [%date% %time%] Upgrading pip... >> "%LOG%"
python -m pip install --upgrade pip >> "%LOG%" 2>&1
echo [%date% %time%] Installing requirements... >> "%LOG%"
pip install -r requirements.txt >> "%LOG%" 2>&1

echo [%date% %time%] Setup complete. >> "%LOG%"
echo Setup complete. Logs: "%LOG%"
exit /b 0
