@echo off
REM Runs the live demo. Errors go to run_log.txt.
cd /d "%~dp0"
echo ==== run started %date% %time% > run_log.txt
.venv\Scripts\python -m canvas_app.demo_cursor >> run_log.txt 2>&1
echo RUN_EXIT=%errorlevel% >> run_log.txt
