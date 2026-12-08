@echo off
REM Turns the Jester videos into hand-landmark clips (about 20-40 min, uses most CPU cores).
cd /d "%~dp0\.."
set LOG=tools\jester_extract_log.txt
echo ==== jester extract %date% %time% > %LOG%
.venv\Scripts\python -u -m canvas_app.learning.jester_extract %* >> %LOG% 2>&1
echo JESTER_EXTRACT_EXIT=%errorlevel% >> %LOG%
