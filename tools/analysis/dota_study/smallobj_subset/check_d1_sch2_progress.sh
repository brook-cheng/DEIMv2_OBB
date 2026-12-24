#!/bin/bash
sshpass -p 'cx123456' ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  -o ConnectTimeout=15 cx@192.168.1.168 '
REPO=/home/cx/cx_dir/projects/model_research/deimv2_daod
OUT=$REPO/outputs/dota15_cls6_s_fz_d1_sch2
LOG=$OUT/train.log
echo "=== TIME ==="; date
echo "=== TMUX ==="; tmux ls 2>&1
tmux list-panes -t d1_sch2 -F "pane_pid=#{pane_pid} dead=#{pane_dead} cmd=#{pane_current_command}" 2>&1 | head -2
echo "=== LOG ==="; ls -l "$LOG" 2>&1
echo "=== PROGRESS ==="
tr "\r" "\n" < "$LOG" 2>/dev/null | grep -aE "^Epoch [0-9]+:" | tail -2 | cut -c1-220
echo "=== loss lines ==="
grep -aE "loss_density|number of trainable|number of non-trainable|Start training|Total Training Params|Traceback|Error|OutOfMemory|exit reason|Training time|TRAIN_EXIT" "$LOG" 2>/dev/null | tail -8 | cut -c1-200
echo "=== GPU ==="; nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader 2>&1
echo "=== PROC ==="; ps aux | grep "tools/train/train.py" | grep -v grep | grep sch2 | head -3 | cut -c1-170
echo "=== FILES ==="; ls -lh --time-style="+%Y-%m-%d %H:%M" "$OUT" 2>&1 | head -8
'
