#!/bin/bash
sshpass -p 'cx123456' ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  -o ConnectTimeout=15 cx@192.168.1.168 '
REPO=/home/cx/cx_dir/projects/model_research/deimv2_daod
OUT=$REPO/outputs/dota15_cls6_s_fz_d1_sch1
LOG=$OUT/train.log
echo "=== TIME ==="; date
echo "=== TMUX ==="; tmux ls 2>&1
tmux list-panes -t d1_sch1 -F "pane_pid=#{pane_pid} dead=#{pane_dead} cmd=#{pane_current_command} exit=#{pane_dead_status}" 2>&1 | head -3
echo "=== LAST TQDM ==="
tr "\r" "\n" < "$LOG" 2>/dev/null | grep -aE "^Epoch [0-9]+:" | tail -2 | cut -c1-220
echo "=== COMPLETED EPOCHS ==="
tr "\r" "\n" < "$LOG" 2>/dev/null | grep -aE "100%.*1390/1390|1390/1390 \[.*\]" | tail -2 | cut -c1-140
echo "=== VALIDATION AP50 COUNT/LASTs ==="
grep -a "AP @ IoU=0.50" "$LOG" 2>/dev/null | tail -8
echo "=== VALIDATION AP75/mAP last ==="
grep -aE "AP @ IoU=0.75|mAP@0.5:0.95" "$LOG" 2>/dev/null | tail -8
echo "=== EXIT/ERROR ==="
grep -aE "exit reason|Training time|TRAIN_EXIT|Traceback|RuntimeError|OutOfMemory|EarlyStopping|stop_early" "$LOG" 2>/dev/null | tail -8 | cut -c1-160
echo "=== pane tail ==="
tmux capture-pane -p -t d1_sch1 -S -8 2>&1 | tail -8 | cut -c1-160
echo "=== FILES ==="
ls -lh --time-style="+%Y-%m-%d %H:%M" "$OUT" 2>&1 | head -20
echo "=== GPU ==="; nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader 2>&1
echo "=== PROCS ==="; ps aux | grep "tools/train/train.py" | grep -v grep | head -3 | cut -c1-170
'
