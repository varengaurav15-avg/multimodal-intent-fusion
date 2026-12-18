@echo off
rem Saves your Anthropic API key for Nova (Claude in the cloud) and tests it.
rem The key is stored in your Windows user settings, never in this project folder.
cd /d "%~dp0.."
set LOG=tools\set_claude_key_log.txt
echo.
echo  Paste your Anthropic API key (starts with sk-ant-) and press Enter.
echo  Get one at https://platform.claude.com/keys/api-keys
echo.
set /p KEY=  Key: 
if "%KEY%"=="" (echo No key entered. & pause & exit /b 1)
setx NOVA_ANTHROPIC_KEY "%KEY%" >nul
set NOVA_ANTHROPIC_KEY=%KEY%
set KEY=
echo %date% %time% key saved (not shown) > "%LOG%"
echo.
echo  Testing...
.venv\Scripts\python -m tools.check_claude >> "%LOG%" 2>&1
set RC=%errorlevel%
type "%LOG%"
echo.
if %RC%==0 (echo  Done. Restart run_server.bat and Nova uses Claude.) else (echo  Not working yet: see the message above.)
pause
