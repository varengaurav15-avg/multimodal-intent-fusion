@echo off
REM Starts the hands-free maintenance assistant (backend + web UI) and opens the browser.
REM Options:  run_server.bat --no-llm   --no-speech   --whisper-model distil-large-v3
cd /d "%~dp0"
echo ==== server started %date% %time% > server_log.txt
echo.
echo   Starting... first start loads Whisper and the LLM (about 20-40 s).
echo   The browser opens by itself. Close this window to stop.
echo.
start "" /b cmd /c "timeout /t 6 >nul & start "" http://127.0.0.1:8765"
.venv\Scripts\python -m canvas_app.server.app %* 2>> server_log.txt
echo SERVER_EXIT=%errorlevel% >> server_log.txt
echo.
echo Server stopped. Errors (if any) are in server_log.txt
pause
