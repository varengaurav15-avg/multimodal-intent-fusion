@echo off
REM Imports gesture videos filmed by friends into data\clips (only hand landmarks are kept).
REM Put each person's videos in their own folder:  data\videos\<name>\point.mp4, pinch.mp4, ...
REM Then double-click this file. Results: tools\import_videos_log.txt and results\import\<name>.json
cd /d "%~dp0\.."
if not exist data\videos mkdir data\videos
echo ==== import videos %date% %time% > tools\import_videos_log.txt
.venv\Scripts\python -m canvas_app.learning.import_videos --src data\videos %* >> tools\import_videos_log.txt 2>&1
type tools\import_videos_log.txt
echo.
pause
