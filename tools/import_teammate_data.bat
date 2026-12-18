@echo off
REM Imports the gesture clips Pavan recorded (his data\gesture_dataset folder) into data\clips.
REM Usage: drag his gesture_dataset folder onto this file, or run it and paste the folder path.
cd /d "%~dp0\.."
set SRC=%~1
if "%SRC%"=="" set /p SRC=Path to Pavans gesture_dataset folder: 
echo ==== import %date% %time% from "%SRC%" > tools\import_log.txt
.venv\Scripts\python -m canvas_app.learning.import_pavan --src "%SRC%" >> tools\import_log.txt 2>&1
type tools\import_log.txt
echo.
pause
