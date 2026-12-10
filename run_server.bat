@echo off
REM Starts the hands-free maintenance assistant (backend + web UI) and opens the browser.
REM Options:  run_server.bat --no-llm   --no-speech   --whisper-model distil-large-v3
cd /d "%~dp0"
echo ==== server started %date% %time% > server_log.txt
echo.
echo   Loading the local LLM into the GPU (up to 3 minutes the first time)...
curl -s -m 180 http://127.0.0.1:11434/api/generate -d "{\"model\":\"qwen3.5:4b\",\"keep_alive\":\"2h\"}" >> server_log.txt 2>&1
if errorlevel 1 (
  echo   LLM not ready ^(is Ollama running?^). Continuing: it keeps retrying in the background.
  echo LLM_PRELOAD_FAILED >> server_log.txt
)
echo   Starting... loads Whisper and the camera (about 20-40 s).
echo   The browser opens by itself. Close this window to stop.
echo.
start "" /b cmd /c "timeout /t 6 >nul & start "" http://127.0.0.1:8765"
.venv\Scripts\python -m canvas_app.server.app %* 2>> server_log.txt
echo SERVER_EXIT=%errorlevel% >> server_log.txt
echo.
echo Server stopped. Errors (if any) are in server_log.txt
pause
