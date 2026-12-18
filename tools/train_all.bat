@echo off
REM After recording sessions (needs 3+ people): compare training recipes fairly
REM (leave-one-person-out on OUR participants, scored by replaying each take through the live
REM recogniser), train the winner, make it the active model, then train the intent gate. GPU.
REM Takes a few hours; leave the laptop plugged in. Progress: tools\train_log.txt
cd /d "%~dp0\.."
set LOG=tools\train_log.txt
set PY=.venv\Scripts\python -u -m canvas_app.learning
set JI=--init models\pretrained\{model}_jester.pt
set JX=--extra data\clips_jester\train
echo ==== train %date% %time% > %LOG%
REM --- ablation: what does each step buy us? (results\gesture\*_lopo.json)
REM (11 Dec: trimmed to the 4 recipes that matter so it finishes in hours; the others are kept
REM  below as REM lines for the report's full ablation when there is time)
%PY%.train --model all --tag _scratch >> %LOG% 2>&1
%PY%.train --model all %JI% --tag _jester >> %LOG% 2>&1
%PY%.train --model all %JI% %JX% --extra-cap 400 --tag _jester_mix400 >> %LOG% 2>&1
%PY%.train --model all %JI% %JX% --extra-cap 1500 --tag _jester_mix >> %LOG% 2>&1
REM %PY%.train --model all --init models\pretrained\{model}_hagrid.pt --tag _hagrid >> %LOG% 2>&1
REM %PY%.train --model all %JI% %JX% --extra-cap 100 --tag _jester_mix100 >> %LOG% 2>&1
REM %PY%.train --model all %JI% %JX% --extra-cap 400 --no-crops --tag _jester_mix400_nocrops >> %LOG% 2>&1
echo LOPO_EXIT=%errorlevel% >> %LOG%
REM --- pick the best model + recipe by live score, train it on everyone, write active.json
%PY%.select_best --final >> %LOG% 2>&1
echo FINAL_EXIT=%errorlevel% >> %LOG%
%PY%.train_intent >> %LOG% 2>&1
echo INTENT_EXIT=%errorlevel% >> %LOG%
echo RESULT: TRAIN_DONE >> %LOG%
