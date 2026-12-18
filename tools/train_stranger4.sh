#!/bin/sh
# 17 Dec, batch 4: aim for >= 90% recall / precision / ignored on strangers. Batch 3's main error was a
# relaxed hand read as fist (none -> fist), and recall ~0.7. So: all IPN training windows (clips_ipn_big:
# point 1,932, none 975), many more HaGRID "none" hand shapes (1,500) as hard negatives, HaGRID fist /
# peace / point at 400, 6 seeds, then seed ensembles with batch 3.
L=tools/train_stranger4_log.txt
T=".venv/Scripts/python -u -m canvas_app.learning.train --model cnn --final --tau-floor 0.98 --init models\\pretrained\\{model}_jester.pt"
R4='data\clips_jester\train:800 data\clips_ipn_big\train:2000 data\clips_jester_more\train\wave:400 data\clips_hagrid\point:400 data\clips_hagrid\peace:400 data\clips_hagrid\fist:400 data\clips_hagrid\none:1500'
C=models/candidates
echo "==== stranger batch 4 $(date)" > $L
for s in 0 1 2 3 4 5; do
  $T --extra $R4 --seed $s --out $C/r4_s$s >> $L 2>&1
done
echo TRAIN_DONE >> $L
E=".venv/Scripts/python -u -m canvas_app.learning.ensemble"
$E $C/r4_s0 $C/r4_s1 $C/r4_s2 $C/r4_s3 $C/r4_s4 $C/r4_s5 --out $C/r4_ens >> $L 2>&1
$E $C/r1_s0 $C/r1_s1 $C/r1_s2 $C/r1_s3 $C/r1_s4 $C/r2_s0 $C/r2_s1 $C/r2_s2 $C/r2_s3 $C/r2_s4 \
   $C/r4_s0 $C/r4_s1 $C/r4_s2 $C/r4_s3 $C/r4_s4 $C/r4_s5 --out $C/r124_ens >> $L 2>&1
echo ENS_DONE >> $L
