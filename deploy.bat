
@echo off
setlocal enabledelayedexpansion

set "ROOT=%~dp0"
set "LOGDIR=G:\HuggingFace\HF_Agent_Package\Logs"
if not exist "%LOGDIR%" mkdir "%LOGDIR%"
set "LOG=%LOGDIR%\deploy_drop11.log"

echo [%date% %time%] Starting deploy >> "%LOG%"
cd /d "%ROOT%"
call env\Scripts\activate

REM Required: ORCH_NAMESPACE, ORCH_SPACE, ORCH_GIT
if "%ORCH_NAMESPACE%"=="" (
  echo ORCH_NAMESPACE not set. >> "%LOG%"
  echo Set ORCH_NAMESPACE and rerun.
  exit /b 1
)
if "%ORCH_SPACE%"=="" (
  echo ORCH_SPACE not set. >> "%LOG%"
  echo Set ORCH_SPACE and rerun.
  exit /b 1
)
if "%ORCH_GIT%"=="" (
  echo ORCH_GIT not set. >> "%LOG%"
  echo Set ORCH_GIT and rerun.
  exit /b 1
)
if "%HF_TOKEN%"=="" (
  echo HF_TOKEN not set in environment. >> "%LOG%"
  echo Set HF_TOKEN and rerun (setx HF_TOKEN yourtoken && new shell).
  exit /b 1
)

echo [%date% %time%] Env OK. Running orchestrator... >> "%LOG%"
python app.py >> "%LOG%" 2>&1
set "ERR=%ERRORLEVEL%"
echo [%date% %time%] Exit code: !ERR! >> "%LOG%"
if not "!ERR!"=="0" (
  echo Deploy failed. See "%LOG%"
  exit /b !ERR!
)

echo Done. Logs: "%LOG%"
exit /b 0
