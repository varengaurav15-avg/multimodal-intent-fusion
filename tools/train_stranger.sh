#!/bin/sh
# 16 Dec, batch 3: models for strangers. New augmentation (finger lengths, foreshortening, pose wander),
# IPN Hand training people, no Jester "turning hand" (it is not our loop). 5 seeds per recipe, then
# seed ensembles. Tested on people never trained on: IPN test people + Jester validation people,
# tau chosen on half of them, result reported on the other half (stranger_eval --pick-tau).
L=tools/train_stranger_log.txt
T=".venv/Scripts/python -u -m canvas_app.learning.train --model cnn --final --tau-floor 0.98 --init models\\pretrained\\{model}_jester.pt"
R1='data\clips_jester\train:800 data\clips_ipn\train:1200 data\clips_jester_more\train\wave:400'
HP='data\clips_hagrid\point:400 data\clips_hagrid\peace:400 data\clips_hagrid\none:400'
C=models/candidates
echo "==== stranger batch $(date)" > $L
for s in 0 1 2 3 4; do
  $T --extra $R1 --seed $s --out $C/r1_s$s >> $L 2>&1
  $T --extra $R1 $HP --seed $s --out $C/r2_s$s >> $L 2>&1
done
for s in 0 1; do
  $T --extra $R1 --seed $s --aug-basic --out $C/r1basic_s$s >> $L 2>&1
done
echo TRAIN_DONE >> $L
E=".venv/Scripts/python -u -m canvas_app.learning.ensemble"
$E $C/r1_s0 $C/r1_s1 $C/r1_s2 $C/r1_s3 $C/r1_s4 --out $C/r1_ens >> $L 2>&1
$E $C/r2_s0 $C/r2_s1 $C/r2_s2 $C/r2_s3 $C/r2_s4 --out $C/r2_ens >> $L 2>&1
$E $C/r1_s0 $C/r1_s1 $C/r1_s2 $C/r1_s3 $C/r1_s4 $C/r2_s0 $C/r2_s1 $C/r2_s2 $C/r2_s3 $C/r2_s4 --out $C/r12_ens >> $L 2>&1
echo ENS_DONE >> $L
.venv/Scripts/python -u -m canvas_app.learning.stranger_eval models/gesture $C/r1_ens $C/r2_ens $C/r12_ens \
  $C/r1_s0 $C/r1_s1 $C/r2_s0 $C/r2_s1 $C/r1basic_s0 $C/r1basic_s1 \
  --clips data/clips_ipn/test data/clips_jester/val data/clips_jester_more/val/wave --pick-tau --tau 0.95 0.99 \
  --name batch3 >> $L 2>&1
echo EVAL_DONE >> $L
