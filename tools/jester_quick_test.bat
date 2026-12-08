@echo off
REM 60-video dry run of the Jester extractor (1-2 min) to check everything works.
cd /d "%~dp0\.."
set LOG=tools\jester_quick_log.txt
echo ==== jester quick test %date% %time% > %LOG%
.venv\Scripts\python -u -m canvas_app.learning.jester_extract --limit 60 --workers 6 --out data\clips_jester_test >> %LOG% 2>&1
echo JESTER_QUICK_EXIT=%errorlevel% >> %LOG%
