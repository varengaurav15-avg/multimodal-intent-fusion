@echo off
REM Checks Python, packages, models, webcam + hand/face tracking, microphone. Output: check_log.txt
cd /d "%~dp0"
.venv\Scripts\python check_env.py > check_log.txt 2>&1
echo RESULT: DONE >> check_log.txt
