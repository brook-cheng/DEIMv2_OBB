#!/bin/bash
sshpass -p 'cx123456' ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  -o ConnectTimeout=15 cx@192.168.1.168 '
REPO=/home/cx/cx_dir/projects/model_research/deimv2_daod
echo "=== HOST / TIME ==="; hostname; date
echo "=== TMUX ==="; tmux ls 2>&1
for s in d1_sch1 d1_sch2 d2_tinyformer d2_redhf; do
  echo "--- $s ---"; tmux list-panes -t $s -F "dead=#{pane_dead} exit=#{pane_dead_status} pid=#{pane_pid}" 2>&1 | head -1
done
echo "=== d1_sch2 ==="
L=$REPO/outputs/dota15_cls6_s_fz_d1_sch2/train.log
tr "\r" "\n" < "$L" | grep -aE "^Epoch [0-9]+:" | tail -1 | cut -c1-200
grep -aE "exit reason|Training time" "$L" | tail -2
echo "--- d1_sch2 last vals ---"
grep -aE "AP @ IoU=0.50|AP @ IoU=0.75|mAP@0.5:0.95" "$L" | tail -9
echo "--- d1_sch2 files ---"; ls -lh --time-style="+%Y-%m-%d %H:%M" "$REPO/outputs/dota15_cls6_s_fz_d1_sch2" | grep -E "pth|log.txt|train.log" | tail -12
echo "=== d2_redhf ==="
L2=$REPO/outputs/dota15_cls6_s_fz_d2_redhf/train.log
tr "\r" "\n" < "$L2" | grep -aE "^Epoch [0-9]+:" | tail -1 | cut -c1-220
grep -aE "exit reason|Training time|Traceback|Error|OutOfMemory" "$L2" | tail -3
echo "=== active train procs ==="; ps aux | grep "tools/train/train.py" | grep -v grep | awk "{print \$2, \$3, \$4, \$10, \$11, \$12, \$13, \$14}" | head -10
echo "=== GPU ==="; nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader
'
