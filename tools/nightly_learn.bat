@echo off
rem Nightly self-learning: retrains on what the day collected and keeps it only if it is better on
rem people it never saw. Skips itself while the app is running. Log: tools\nightly_learn_log.txt
cd /d "%~dp0.."
set LOG=tools\nightly_learn_log.txt
echo ==== %date% %time% >> "%LOG%"
.venv\Scripts\python -u -m canvas_app.selflearn.nightly %* >> "%LOG%" 2>&1
echo exit %errorlevel% >> "%LOG%"
