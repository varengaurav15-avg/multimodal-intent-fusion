@echo off
REM After recording sessions: compare training recipes fairly (leave-one-person-out on OUR
REM participants), then train the deployable models and the intent gate. GPU.
cd /d "%~dp0\.."
set LOG=tools\train_log.txt
set PY=.venv\Scripts\python -u -m canvas_app.learning
echo ==== train %date% %time% > %LOG%
REM --- ablation: what does each pre-training stage buy us? (results\gesture\*.json)
%PY%.train --model all --tag _scratch >> %LOG% 2>&1
%PY%.train --model all --init models\pretrained\{model}_hagrid.pt --tag _hagrid >> %LOG% 2>&1
%PY%.train --model all --init models\pretrained\{model}_jester.pt --tag _jester >> %LOG% 2>&1
%PY%.train --model all --init models\pretrained\{model}_jester.pt --extra data\clips_jester\train --tag _jester_mix >> %LOG% 2>&1
echo LOPO_EXIT=%errorlevel% >> %LOG%
REM --- deployable models (best recipe expected: jester init + mixing; check the table first)
%PY%.train --model all --final --init models\pretrained\{model}_jester.pt --extra data\clips_jester\train >> %LOG% 2>&1
echo FINAL_EXIT=%errorlevel% >> %LOG%
%PY%.train_intent --model cnn >> %LOG% 2>&1
echo INTENT_EXIT=%errorlevel% >> %LOG%
echo RESULT: TRAIN_DONE >> %LOG%
