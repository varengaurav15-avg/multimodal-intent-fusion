#!/bin/sh
# 17 Dec, batch 5: the batch-4 recipe on the other three architectures (GRU, Transformer, ST-GCN), so the
# ensemble mixes models that make different mistakes (6 cnn seeds alone missed the same unsure swipes).
L=tools/train_stranger5_log.txt
R4='data\clips_jester\train:800 data\clips_ipn_big\train:2000 data\clips_jester_more\train\wave:400 data\clips_hagrid\point:400 data\clips_hagrid\peace:400 data\clips_hagrid\fist:400 data\clips_hagrid\none:1500'
C=models/candidates
echo "==== stranger batch 5 $(date)" > $L
for m in gru transformer stgcn; do
  .venv/Scripts/python -u -m canvas_app.learning.train --model $m --final --tau-floor 0.98 \
    --init "models\\pretrained\\{model}_jester.pt" --extra $R4 --seed 0 --out $C/r4${m}_s0 >> $L 2>&1
  echo "MODEL_DONE $m $(date)" >> $L
done
echo TRAIN_DONE >> $L
E=".venv/Scripts/python -u -m canvas_app.learning.ensemble"
$E $C/r4_s0 $C/r4_s1 $C/r4_s2 $C/r4_s3 $C/r4_s4 $C/r4_s5 $C/r4gru_s0 $C/r4transformer_s0 $C/r4stgcn_s0 --out $C/r4mix_ens >> $L 2>&1
$E $C/r4_s0 $C/r4_s1 $C/r4gru_s0 $C/r4transformer_s0 $C/r4stgcn_s0 --out $C/r4mix5_ens >> $L 2>&1
echo ENS_DONE >> $L
