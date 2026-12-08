@echo off
REM Downloads and installs everything the project needs (except Jester, which runs in its own window).
REM Safe to run again: finished steps are skipped. Progress: tools\download_log.txt
setlocal enabledelayedexpansion
cd /d "%~dp0\.."
set L=tools\download_log.txt
set PY=.venv\Scripts\python
echo ==== download started %date% %time% > %L%
if not exist data mkdir data
if not exist models mkdir models

start "Jester download" cmd /c tools\download_jester.bat

echo [1/8] PyTorch with CUDA (GPU)...
set TORCH_OK=0
for %%C in (cu132 cu134 cu130) do (
  if !TORCH_OK!==0 (
    %PY% -m pip install --retries 10 --timeout 120 "torch==2.15.0+%%C" --index-url https://download.pytorch.org/whl/%%C --extra-index-url https://pypi.org/simple >> %L% 2>&1
    %PY% -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" >> %L% 2>&1 && set TORCH_OK=1 && echo TORCH_CUDA_BUILD=%%C >> %L%
  )
)
echo TORCH_OK=!TORCH_OK! >> %L%
%PY% -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')" >> %L% 2>&1

echo [2/8] Backend packages (web server, speech, LLM client, CUDA libs for speech)...
%PY% -m pip install --retries 10 --timeout 120 fastapi "uvicorn[standard]" python-multipart faster-whisper huggingface_hub ollama nvidia-cublas-cu12 "nvidia-cudnn-cu12==9.*" >> %L% 2>&1
echo PIP_BACKEND_EXIT=%errorlevel% >> %L%

echo [3/8] LLM models through Ollama...
ollama pull qwen3.5:4b >> %L% 2>&1
echo OLLAMA_QWEN35_4B_EXIT=%errorlevel% >> %L%
ollama pull qwen3:4b >> %L% 2>&1
echo OLLAMA_QWEN3_4B_EXIT=%errorlevel% >> %L%

echo [4/8] Speech recognition models (Whisper large-v3-turbo + distil-large-v3)...
%PY% -c "from faster_whisper import download_model as d; print(d('large-v3-turbo', output_dir='models/whisper/large-v3-turbo')); print(d('distil-large-v3', output_dir='models/whisper/distil-large-v3'))" >> %L% 2>&1
echo WHISPER_EXIT=%errorlevel% >> %L%

echo [5/8] Face recognition model (ArcFace buffalo_l)...
if not exist models\face mkdir models\face
if not exist models\face\w600k_r50.onnx (
  curl.exe -sSL --retry 20 --retry-all-errors -C - -o models\face\buffalo_l.zip https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip >> %L% 2>&1
  tar.exe -xf models\face\buffalo_l.zip -C models\face >> %L% 2>&1
  if exist models\face\buffalo_l\w600k_r50.onnx move /y models\face\buffalo_l\*.onnx models\face\ >> %L% 2>&1
)
if exist models\face\w600k_r50.onnx (echo FACE_RECOG=OK >> %L%) else (echo FACE_RECOG=MISSING >> %L%)

echo [6/8] HaGRIDv2 annotations with hand landmarks...
if not exist data\hagrid mkdir data\hagrid
if not exist data\hagrid\annotations.ok (
  curl.exe -sSL --retry 20 --retry-all-errors -C - -o data\hagrid\annotations.zip https://rndml-team-cv.obs.ru-moscow-1.hc.sbercloud.ru/datasets/hagrid_v2/annotations_with_landmarks/annotations.zip >> %L% 2>&1
  tar.exe -xf data\hagrid\annotations.zip -C data\hagrid >> %L% 2>&1 && echo ok> data\hagrid\annotations.ok
)
if exist data\hagrid\annotations.ok (echo HAGRID=OK >> %L%) else (echo HAGRID=MISSING >> %L%)

echo [7/8] Vosk Indian-English model (fallback speech)...
if not exist models\vosk-model-small-en-in-0.4 (
  curl.exe -sSL --retry 20 --retry-all-errors -C - -o models\vosk-en-in.zip https://alphacephei.com/vosk/models/vosk-model-small-en-in-0.4.zip >> %L% 2>&1
  tar.exe -xf models\vosk-en-in.zip -C models >> %L% 2>&1
)
if exist models\vosk-model-small-en-in-0.4 (echo VOSK_EN_IN=OK >> %L%) else (echo VOSK_EN_IN=MISSING >> %L%)

echo [8/8] Checking GPU for speech recognition...
%PY% -c "import os,nvidia.cublas,nvidia.cudnn; [os.add_dll_directory(os.path.join(list(m.__path__)[0],'bin')) for m in (nvidia.cublas, nvidia.cudnn)]; import ctranslate2; print('ctranslate2 cuda devices', ctranslate2.get_cuda_device_count())" >> %L% 2>&1
echo RESULT: CORE_DOWNLOADS_DONE >> %L%
echo Done. Jester keeps downloading in its own window.
timeout /t 10 >nul
