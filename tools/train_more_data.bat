@echo off
REM Use the public datasets in full (16 Dec): HaGRIDv2 still hands of ~22,000 people turned into
REM held-pose clips (point / peace / fist / nothing) and the rest of Jester (Shaking Hand -> wave,
REM Turning Hand -> loop). Builds the clips if missing, compares recipes leave-one-person-out on OUR
REM people (live replay score), and makes the best model active ONLY if it beats the current one.
REM About 1.5-2 hours on the GPU; leave the laptop plugged in. Progress: tools\train_more_log.txt
cd /d "%~dp0\.."
set LOG=tools\train_more_log.txt
set PY=.venv\Scripts\python -u -m canvas_app.learning
set JI=--init models\pretrained\{model}_jester.pt
echo ==== train_more %date% %time% > %LOG%
if not exist data\clips_hagrid\meta.json %PY%.hagrid_clips --per-class 6000 >> %LOG% 2>&1
if not exist data\clips_jester_more\meta.json %PY%.jester_extract --set more >> %LOG% 2>&1
REM 16 Dec first run: all HaGRID classes at 1500 helped point/peace but hurt fist, loop and false fires
REM (live score 0.189 vs 0.266). So: only the HaGRID shapes that helped, at 400, and Jester wave alone.
%PY%.train --model cnn %JI% --extra data\clips_jester\train:400 data\clips_hagrid\point:400 data\clips_hagrid\peace:400 --tag _jester_hpp >> %LOG% 2>&1
%PY%.train --model cnn %JI% --extra data\clips_jester\train:400 data\clips_jester_more\train\wave:400 --tag _jester_wave >> %LOG% 2>&1
%PY%.train --model cnn %JI% --extra data\clips_jester\train:400 data\clips_hagrid\point:400 data\clips_hagrid\peace:400 data\clips_jester_more\train\wave:400 --tag _jester_hpp_wave >> %LOG% 2>&1
echo LOPO_EXIT=%errorlevel% >> %LOG%
%PY%.select_best --final >> %LOG% 2>&1
echo FINAL_EXIT=%errorlevel% >> %LOG%
%PY%.train_intent >> %LOG% 2>&1
echo INTENT_EXIT=%errorlevel% >> %LOG%
echo RESULT: TRAIN_MORE_DONE >> %LOG%
