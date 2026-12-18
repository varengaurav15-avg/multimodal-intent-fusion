#!/bin/sh
# 16 Dec, second batch: the same recipes plus IPN Hand's TRAINING people; tested on IPN's TEST people
# (official split, no person on both sides) and compared with every model on that same test set.
L=tools/train_candidates_ipn_log.txt
T=".venv/Scripts/python -u -m canvas_app.learning.train --model cnn --final --tau-floor 0.98 --init models\\pretrained\\{model}_jester.pt"
J='data\clips_jester\train:400'
I='data\clips_ipn\train:400'
HPP='data\clips_hagrid\point:400 data\clips_hagrid\peace:400'
W='data\clips_jester_more\train\wave:400'
echo "==== candidates ipn $(date)" > $L
$T --extra $J $I --seed 0 --out models/candidates/ipn_s0 >> $L 2>&1
$T --extra $J $I --seed 1 --out models/candidates/ipn_s1 >> $L 2>&1
$T --extra $J $I $HPP $W --seed 0 --out models/candidates/ipn_hpp_wave_s0 >> $L 2>&1
$T --extra $J $I $HPP $W --seed 1 --out models/candidates/ipn_hpp_wave_s1 >> $L 2>&1
echo TRAIN_DONE >> $L
.venv/Scripts/python -u -m canvas_app.learning.stranger_eval models/gesture models/candidates/* \
  --clips data/clips_ipn/test --tau 0.95 0.9 >> $L 2>&1
echo EVAL_DONE >> $L
