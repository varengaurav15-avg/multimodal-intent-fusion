@echo off
REM One-minute personal gesture setup (what a new user does in the app). Sign in with Face ID first
REM (tools\faceid_enroll.bat). Then double-click this, pick your hand, follow the screen: 2 takes per gesture.
cd /d "%~dp0\.."
set LOG=tools\quick_setup_log.txt
echo ==== quick setup %date% %time% >> %LOG%
curl -s -m 2 http://127.0.0.1:8765/api/state >nul 2>&1
if errorlevel 1 (
  echo Starting the server ^(camera only, no speech^)... wait about 30 s.
  echo starting server --no-speech >> %LOG%
  start "TF-1 server" /min cmd /c ".venv\Scripts\python -m canvas_app.server.app --no-speech 2>> server_log.txt"
  timeout /t 30 >nul
)
choice /c RL /m "Which hand do you use for gestures? R = right, L = left"
if errorlevel 2 (set HAND=left) else (set HAND=right)
.venv\Scripts\python tools\record_gestures.py --quick %HAND% 2>> %LOG%
echo QUICK_SETUP_EXIT=%errorlevel% >> %LOG%
echo.
pause