@echo off
REM Pre-training on PUBLIC data (no volunteers needed). GPU. Roughly 30-60 min in total.
REM   Stage 1: HaGRID hand SHAPES (tens of thousands of people)
REM   Stage 2: Jester swipe MOTION (~1,300 people), starting from stage 1
cd /d "%~dp0\.."
set LOG=tools\pretrain_log.txt
echo ==== pretrain %date% %time% > %LOG%
.venv\Scripts\python -u -m canvas_app.learning.pretrain_hagrid --ann data\hagrid\annotations --model all >> %LOG% 2>&1
echo HAGRID_PRETRAIN_EXIT=%errorlevel% >> %LOG%
.venv\Scripts\python -u -m canvas_app.learning.pretrain_jester --model all >> %LOG% 2>&1
echo JESTER_PRETRAIN_EXIT=%errorlevel% >> %LOG%
echo RESULT: PRETRAIN_DONE >> %LOG%
