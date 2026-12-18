#!/bin/sh
# 16 Dec: final models of each recipe into models/candidates/<name> (the live model is untouched),
# then the stranger test on IPN Hand people (never used for training).
L=tools/train_candidates_log.txt
T=".venv/Scripts/python -u -m canvas_app.learning.train --model cnn --final --tau-floor 0.98 --init models\\pretrained\\{model}_jester.pt"
J='data\clips_jester\train:400'
HPP='data\clips_hagrid\point:400 data\clips_hagrid\peace:400'
W='data\clips_jester_more\train\wave:400'
echo "==== candidates $(date)" > $L
$T --extra $J --seed 1 --out models/candidates/base_s1 >> $L 2>&1
$T --extra $J $HPP $W --seed 0 --out models/candidates/hpp_wave_s0 >> $L 2>&1
$T --extra $J $HPP $W --seed 1 --out models/candidates/hpp_wave_s1 >> $L 2>&1
$T --extra $J 'data\clips_hagrid:1500' --seed 0 --out models/candidates/hagrid_all_s0 >> $L 2>&1
$T --extra $J $W --seed 0 --out models/candidates/wave_s0 >> $L 2>&1
$T --extra $J 'data\clips_hagrid:1500' $W 'data\clips_jester_more\train\loop:400' --seed 0 --out models/candidates/all_public_s0 >> $L 2>&1
echo TRAIN_DONE >> $L
.venv/Scripts/python -u -m canvas_app.learning.stranger_eval models/gesture models/candidates/base_s1 \
  models/candidates/hpp_wave_s0 models/candidates/hpp_wave_s1 models/candidates/hagrid_all_s0 \
  models/candidates/wave_s0 models/candidates/all_public_s0 --clips data/clips_ipn >> $L 2>&1
echo EVAL_DONE >> $L
