@echo off
REM Starts the hands-free maintenance assistant (backend + web UI) and opens the browser.
REM Options:  run_server.bat --no-llm   --no-speech   --whisper-model distil-large-v3
cd /d "%~dp0"
echo ==== server started %date% %time% > server_log.txt
echo.
echo   Loading the local LLM into the GPU (up to 3 minutes the first time)...
curl -s -m 180 http://127.0.0.1:11434/api/generate -d "{\"model\":\"qwen3.5:4b\",\"keep_alive\":\"2h\",\"options\":{\"num_ctx\":8192}}" >> server_log.txt 2>&1
if errorlevel 1 (
  echo   LLM not ready ^(is Ollama running?^). Continuing: it keeps retrying in the background.
  echo LLM_PRELOAD_FAILED >> server_log.txt
)
echo   Starting... loads Whisper and the camera (about 20-40 s).
echo   The browser opens by itself. Close this window to stop.
echo.
if not "%NO_BROWSER%"=="1" start "" /b cmd /c "timeout /t 6 >nul & start "" http://127.0.0.1:8765"
set RESTARTS=0
:run
.venv\Scripts\python -X faulthandler -m canvas_app.server.app %* 2>> server_log.txt
set CODE=%errorlevel%
echo SERVER_EXIT=%CODE% >> server_log.txt
if "%CODE%"=="0" goto stopped
REM Crashed (not a normal stop): start again by itself, so a demo never ends on a dead page.
set /a RESTARTS+=1
if %RESTARTS% GTR 20 goto stopped
echo   The server stopped unexpectedly (code %CODE%). Restarting in 3 s... (restart %RESTARTS%)
echo ==== auto-restart %RESTARTS% after exit %CODE% at %date% %time% >> server_log.txt
timeout /t 3 >nul
goto run
:stopped
echo.
echo Server stopped. Errors (if any) are in server_log.txt
pause
