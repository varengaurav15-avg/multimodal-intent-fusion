@echo off
rem Saves a FREE API key for Nova's cloud brain (a large open model on a free tier) and tests it.
rem The key is stored in your Windows user settings, never in this project folder.
cd /d "%~dp0.."
set LOG=tools\set_free_key_log.txt
echo.
echo  Which free service?
echo    1 = Groq            key from https://console.groq.com/keys
echo    2 = Google Gemini   key from https://aistudio.google.com/apikey
echo  Best: set up both (run this twice). Nova uses Gemini first (bigger free limits), then Groq.
echo.
set /p WHICH=  Type 1 or 2 and press Enter: 
set URL=https://api.groq.com/openai/v1
set SLOT=
if "%WHICH%"=="2" set URL=https://generativelanguage.googleapis.com/v1beta/openai
if "%WHICH%"=="2" set SLOT=2
echo.
echo  Paste the API key and press Enter.
set /p KEY=  Key: 
if "%KEY%"=="" (echo No key entered. & pause & exit /b 1)
setx NOVA_FREE%SLOT%_KEY "%KEY%" >nul
setx NOVA_FREE%SLOT%_URL "%URL%" >nul
set NOVA_FREE%SLOT%_KEY=%KEY%
set NOVA_FREE%SLOT%_URL=%URL%
set KEY=
echo %date% %time% key saved (not shown), service %URL% > "%LOG%"
echo.
echo  Testing...
.venv\Scripts\python -m tools.check_free %SLOT% >> "%LOG%" 2>&1
set RC=%errorlevel%
type "%LOG%"
echo.
if %RC%==0 (echo  Done. Restart run_server.bat and Nova uses the big model when online.) else (echo  Not working yet: see the message above.)
pause
