@echo off
REM Per-user head-direction calibration. Usage: double-click, then type your participant id.
cd /d "%~dp0"
set /p USERID=Participant id (e.g. varun or P01): 
.venv\Scripts\python -m canvas_app.calibrate_gaze --user %USERID%
pause
