@echo off
setlocal enabledelayedexpansion
REM Extra model: MediaPipe's own gesture recogniser (second opinion for strangers, thumbs up/down).
cd /d "%~dp0\.."
set LOG=tools\download_extra_log.txt
echo ==== extra download %date% %time% > %LOG%
if not exist models mkdir models
curl.exe -sSL --retry 10 -C - -o models\gesture_recognizer.task https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/latest/gesture_recognizer.task >> %LOG% 2>&1
echo GESTURE_RECOGNIZER_EXIT=!errorlevel! >> %LOG%
for %%A in (models\gesture_recognizer.task) do echo GESTURE_RECOGNIZER_BYTES=%%~zA >> %LOG%
ollama list >> %LOG% 2>&1
echo RESULT: EXTRA_DONE >> %LOG%
