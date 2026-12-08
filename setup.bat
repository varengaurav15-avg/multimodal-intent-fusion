@echo off
REM One-time setup: Python venv, libraries, model files. Safe to run again.
REM Progress goes to setup_log.txt. Retries flaky downloads.
setlocal enabledelayedexpansion
cd /d "%~dp0"
set LOG=setup_log.txt
echo ==== setup started %date% %time% > %LOG%

set PY=
for %%V in (3.11 3.12 3.10) do (
  if not defined PY (
    py -%%V --version >nul 2>&1 && set PY=py -%%V
  )
)
if not defined PY (
  echo RESULT: NO_SUPPORTED_PYTHON >> %LOG%
  echo No supported Python found. Install Python 3.11 from python.org, then run this again.
  pause
  exit /b 1
)
echo Using: %PY% >> %LOG%

if not exist .venv\Scripts\python.exe (
  echo Creating virtual environment...
  %PY% -m venv .venv >> %LOG% 2>&1
)
set PIP=.venv\Scripts\python -m pip install --retries 10 --timeout 60 --resume-retries 30
REM If the wheelhouse folder has the packages (sent ahead of time), install from it offline.
if exist wheelhouse\SHA256SUMS set PIP=%PIP% --find-links wheelhouse --prefer-binary
if exist wheelhouse\*.part0* del /q wheelhouse\*.part0*

echo [1/4] Updating pip...
.venv\Scripts\python -m pip install --upgrade pip >> %LOG% 2>&1

echo [2/4] Installing core libraries (everything except PyTorch)...
findstr /v /i "torch" requirements.txt > "%TEMP%\req_core.txt"
set CORE_EXIT=1
for /l %%N in (1,1,5) do (
  if !CORE_EXIT! neq 0 (
    %PIP% -r "%TEMP%\req_core.txt" >> %LOG% 2>&1
    set CORE_EXIT=!errorlevel!
    echo CORE_ATTEMPT_%%N_EXIT=!CORE_EXIT! >> %LOG%
  )
)

echo [3/4] Checking model files...
if not exist models mkdir models
if exist models\hand_landmarker.task for %%A in (models\hand_landmarker.task) do if %%~zA LSS 5000000 del models\hand_landmarker.task
if not exist models\hand_landmarker.task (
  echo   downloading hand model...
  for /l %%N in (1,1,10) do (
    if not exist models\hand_landmarker.task.ok (
      curl.exe -sSL -C - -o models\hand_landmarker.task https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task >> %LOG% 2>&1
      for %%A in (models\hand_landmarker.task) do if %%~zA GEQ 5000000 echo ok> models\hand_landmarker.task.ok
    )
  )
  if exist models\hand_landmarker.task.ok del models\hand_landmarker.task.ok
)
if exist models\face_landmarker.task for %%A in (models\face_landmarker.task) do if %%~zA LSS 3000000 del models\face_landmarker.task
if not exist models\face_landmarker.task (
  echo   downloading face model...
  for /l %%N in (1,1,10) do (
    if not exist models\face_landmarker.task.ok (
      curl.exe -sSL -C - -o models\face_landmarker.task https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task >> %LOG% 2>&1
      for %%A in (models\face_landmarker.task) do if %%~zA GEQ 3000000 echo ok> models\face_landmarker.task.ok
    )
  )
  if exist models\face_landmarker.task.ok del models\face_landmarker.task.ok
)
if not exist models\vosk-model-small-en-us-0.15\conf\model.conf (
  if exist models\vosk-model-small-en-us-0.15 rmdir /s /q models\vosk-model-small-en-us-0.15
  echo   downloading speech model, about 40 MB...
  set VOSK_OK=0
  for /l %%N in (1,1,15) do (
    if !VOSK_OK!==0 (
      curl.exe -sSL -C - -o models\vosk.zip https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip >> %LOG% 2>&1
      tar.exe -tf models\vosk.zip >nul 2>&1 && set VOSK_OK=1
      echo VOSK_ATTEMPT_%%N_OK=!VOSK_OK! >> %LOG%
    )
  )
  if !VOSK_OK!==1 (
    tar.exe -xf models\vosk.zip -C models >> %LOG% 2>&1
    del models\vosk.zip
  )
)
if exist models\vosk-model-small-en-us-0.15\conf\model.conf (echo VOSK_MODEL=OK >> %LOG%) else (echo VOSK_MODEL=MISSING >> %LOG%)
if exist models\face_landmarker.task (echo FACE_MODEL=OK >> %LOG%) else (echo FACE_MODEL=MISSING >> %LOG%)
if exist models\hand_landmarker.task (echo HAND_MODEL=OK >> %LOG%) else (echo HAND_MODEL=MISSING >> %LOG%)

echo ---- core import check >> %LOG%
.venv\Scripts\python -c "import sys, numpy, cv2, mediapipe, vosk, sounddevice, onnxruntime; print('python', sys.version.split()[0], '| numpy', numpy.__version__, '| opencv', cv2.__version__, '| mediapipe', mediapipe.__version__)" >> %LOG% 2>&1
echo CORE_IMPORT_EXIT=%errorlevel% >> %LOG%
echo RESULT: CORE_DONE >> %LOG%

echo [4/4] Installing PyTorch (only needed later for training; large download)...
set TORCH_EXIT=1
for /l %%N in (1,1,3) do (
  if !TORCH_EXIT! neq 0 (
    %PIP% "torch>=2.2,<3" >> %LOG% 2>&1
    set TORCH_EXIT=!errorlevel!
  )
)
echo TORCH_EXIT=!TORCH_EXIT! >> %LOG%
echo RESULT: SETUP_DONE >> %LOG%
echo Setup finished. You can close this window.
timeout /t 5 >nul
