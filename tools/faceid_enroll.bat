@echo off
REM Face ID setup (until the web UI exists). Double-click, type your name, follow the hints.
REM Starts the server without speech if it is not running (keeps the GPU free for training).
cd /d "%~dp0\.."
set LOG=tools\faceid_enroll_log.txt
echo ==== faceid enroll %date% %time% > %LOG%
curl -s -m 2 http://127.0.0.1:8765/api/state >nul 2>&1
if errorlevel 1 (
  echo Starting the server ^(camera + Face ID, no speech^)...
  echo starting server --no-speech >> %LOG%
  start "TF-1 server" /min cmd /c ".venv\Scripts\python -m canvas_app.server.app --no-speech 2>> server_log.txt"
)
start "" cmd /c "timeout /t 8 >nul & start "" http://127.0.0.1:8765"
.venv\Scripts\python tools\faceid_enroll.py --role operator
echo FACEID_ENROLL_EXIT=%errorlevel% >> %LOG%
echo.
pause
