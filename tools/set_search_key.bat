@echo off
rem Gives Nova full web search (free Tavily plan, 1,000 searches a month, no card) and an optional home city
rem for "what's the weather". Keys are stored in your Windows user settings, never in this project folder.
cd /d "%~dp0.."
set LOG=tools\set_search_key_log.txt
echo.
echo  1. Open https://app.tavily.com and sign up (free plan).
echo  2. Copy your API key (it starts with tvly-).
echo  Leave it empty and press Enter to skip (Nova then uses news headlines for web questions).
echo.
set /p KEY=  Tavily key: 
if not "%KEY%"=="" setx NOVA_SEARCH_KEY "%KEY%" >nul
if not "%KEY%"=="" set NOVA_SEARCH_KEY=%KEY%
set KEY=
echo.
echo  Your city, used for "Hey Nova, what's the weather" only if you don't share your location. Empty = Nova asks.
set /p CITY=  City: 
if not "%CITY%"=="" setx NOVA_CITY "%CITY%" >nul
if not "%CITY%"=="" set NOVA_CITY=%CITY%
echo %date% %time% settings saved (key not shown) > "%LOG%"
echo.
echo  Testing...
.venv\Scripts\python -m tools.check_web >> "%LOG%" 2>&1
set RC=%errorlevel%
type "%LOG%"
echo.
if %RC%==0 (echo  Done. Restart run_server.bat to use it.) else (echo  Something is not working yet: see the lines above.)
pause
