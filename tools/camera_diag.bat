@echo off
cd /d "%~dp0\.."
.venv\Scripts\python tools\camera_diag.py > tools\diag_log.txt 2>&1
echo RESULT: DONE >> tools\diag_log.txt
