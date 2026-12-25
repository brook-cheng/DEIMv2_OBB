#!/bin/bash
sshpass -p 'cx123456' ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  -o ConnectTimeout=15 cx@192.168.1.168 '
REPO=/home/cx/cx_dir/projects/model_research/deimv2_daod
OUT=$REPO/outputs/dota15_cls6_s_fz_d2_redhf
LOG=$OUT/train.log
echo "=== TIME ==="; date
echo "=== TMUX ==="; tmux list-panes -t d2_redhf -F "dead=#{pane_dead} pid=#{pane_pid}" 2>&1 | head -2
echo "=== LOG ==="; ls -l "$LOG" 2>&1
echo "=== PROGRESS ==="
tr "\r" "\n" < "$LOG" 2>/dev/null | grep -aE "^Epoch [0-9]+:" | tail -2 | cut -c1-230
echo "=== START ==="
grep -aE "building train_dataloader|building val_dataloader|number of trainable|number of non-trainable|Start training|Traceback|Error|OutOfMemory|exit reason|Training time|TRAIN_EXIT" "$LOG" 2>/dev/null | tail -10 | cut -c1-200
echo "=== GPU ==="; nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader
echo "=== FILES ==="; ls -lh "$OUT" 2>&1 | head -8
echo "=== PROCS ==="; ps aux | grep "tools/train/train.py" | grep -v grep | grep redhf | head -4 | cut -c1-170
'
