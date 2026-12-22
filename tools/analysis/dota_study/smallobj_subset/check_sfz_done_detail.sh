#!/bin/bash
sshpass -p 'cx123456' ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  -o ConnectTimeout=15 cx@192.168.1.168 '
REPO=/home/cx/cx_dir/projects/model_research/deimv2_daod
LOG=$REPO/outputs/dota15_cls6_s_fz/train.log
echo "=== pane tail ==="
tmux capture-pane -p -t s_fz -S -6 2>&1 | tail -6 | cut -c1-160
echo "=== stage switch / best lines ==="
grep -aE "Refresh EMA|stage|best_stat|Best|best_epoch|exit reason|TRAIN_EXIT" "$LOG" | tail -12 | cut -c1-160
echo "=== validation summaries count / last AP50s ==="
grep -a "AP @ IoU=0.50" "$LOG" | tail -6
echo "=== ckpt meta check ==="
source /home/cx/miniconda3/etc/profile.d/conda.sh; conda activate deimv2
python - <<PY
import torch
D="/home/cx/cx_dir/projects/model_research/deimv2_daod/outputs/dota15_cls6_s_fz"
for n in ("best_stg1.pth","best_stg2.pth","last.pth"):
    ck=torch.load(D+"/"+n,map_location="cpu",weights_only=False)
    print(n,"last_epoch=",ck.get("last_epoch"),"meta=",ck.get("meta"),"has_ema=", "ema" in ck)
PY
echo "=== disk ==="
df -h /data | tail -1
'
