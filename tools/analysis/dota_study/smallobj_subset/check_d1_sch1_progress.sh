#!/bin/bash
sshpass -p 'cx123456' ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  -o ConnectTimeout=15 cx@192.168.1.168 '
REPO=/home/cx/cx_dir/projects/model_research/deimv2_daod
LOG=$REPO/outputs/dota15_cls6_s_fz_d1_sch1/train.log
echo "=== TIME ==="; date
echo "=== tmux ==="; tmux ls 2>&1; tmux list-panes -t d1_sch1 -F "pane_pid=#{pane_pid} dead=#{pane_dead} cmd=#{pane_current_command}" 2>&1
echo "=== log exists ==="; ls -l "$LOG" 2>&1
echo "=== progress ==="
tr "\r" "\n" < "$LOG" 2>/dev/null | grep -aE "^Epoch |it/s|s/it" | tail -2 | cut -c1-220
echo "=== errors ==="
grep -aE "Traceback|Error|error|OutOfMemory|exit reason|Training time|TRAIN_EXIT" "$LOG" 2>/dev/null | tail -5 | cut -c1-200
echo "=== trainable / model lines ==="
grep -aE "number of trainable|number of non-trainable|Start training|Total Training Params" "$LOG" 2>/dev/null | tail -5
echo "=== GPU ==="; nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader 2>&1
echo "=== proc ==="; ps aux | grep -E "tools/train/train.py" | grep -v grep | head -3 | cut -c1-170
'
