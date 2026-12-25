#!/bin/bash
sshpass -p 'cx123456' ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  -o ConnectTimeout=15 cx@192.168.1.168 '
REPO=/home/cx/cx_dir/projects/model_research/deimv2_daod
echo "=== HOST / TIME ==="; hostname; date
echo "=== TMUX ==="; tmux ls 2>&1
for s in d1_sch1 d1_sch2 d2_tinyformer; do echo "-- $s --"; tmux list-panes -t $s -F "dead=#{pane_dead} exit=#{pane_dead_status}" 2>&1 | head -1; done
echo "=== d2_tinyformer tail log ==="
L=$REPO/outputs/dota15_cls6_s_fz_d2_tinyformer/train.log
grep -aE "exit reason|Training time" "$L" | tail -2
echo "--- final validation summary (last block) ---"
tr "\r" "\n" < "$L" | tail -80 | grep -aE "Validation Summary|AP @|mAP@|Precision|Recall|F1" | tail -8
echo "=== tinyformer val trend last 15 ==="
grep -a "AP @ IoU=0.50" "$L" | tail -15
echo "=== small files ==="
ls -lh --time-style="+%Y-%m-%d %H:%M" "$REPO/outputs/dota15_cls6_s_fz_d2_tinyformer" | grep -E "pth|log.txt|train.log"
echo "=== d1_sch2 progress ==="
tr "\r" "\n" < "$REPO/outputs/dota15_cls6_s_fz_d1_sch2/train.log" | grep -aE "^Epoch [0-9]+:" | tail -1 | cut -c1-200
grep -aE "exit reason|Training time" "$REPO/outputs/dota15_cls6_s_fz_d1_sch2/train.log" | tail -2
echo "=== d1_sch2 last val AP50 ==="; grep -a "AP @ IoU=0.50" "$REPO/outputs/dota15_cls6_s_fz_d1_sch2/train.log" | tail -3
echo "=== GPU ==="; nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader 2>&1
'
