@echo off
REM Gesture recording for one participant (until the web UI exists). Double-click, type an id, follow the screen.
REM Each person needs a DIFFERENT id (gaurav, p02, p03...). Stopping is fine: run again to continue.
cd /d "%~dp0\.."
set LOG=tools\record_gestures_log.txt
echo ==== record gestures %date% %time% >> %LOG%
curl -s -m 2 http://127.0.0.1:8765/api/state >nul 2>&1
if errorlevel 1 (
  echo Starting the server ^(camera only, no speech^)... wait about 30 s.
  echo starting server --no-speech >> %LOG%
  start "TF-1 server" /min cmd /c ".venv\Scripts\python -m canvas_app.server.app --no-speech 2>> server_log.txt"
  timeout /t 30 >nul
)
start "" http://127.0.0.1:8765
.venv\Scripts\python tools\record_gestures.py --takes 15
echo RECORD_EXIT=%errorlevel% >> %LOG%
echo.
pause
