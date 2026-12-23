#!/bin/bash
sshpass -p 'cx123456' ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  -o ConnectTimeout=15 cx@192.168.1.168 '
REPO=/home/cx/cx_dir/projects/model_research/deimv2_daod
OUT=$REPO/outputs/dota15_cls6_s_fz_d1_sch1
LOG=$OUT/train.log
echo "=== TIME ==="; date
echo "=== TMUX ==="; tmux ls 2>&1; tmux list-panes -t d1_sch1 -F "pane_pid=#{pane_pid} dead=#{pane_dead} cmd=#{pane_current_command}" 2>&1
echo "=== PROGRESS (last tqdm) ==="
tr "\r" "\n" < "$LOG" 2>/dev/null | grep -aE "^Epoch [0-9]+:" | tail -3 | cut -c1-220
echo "=== ALL EPOCH COMPLETIONS ==="
tr "\r" "\n" < "$LOG" 2>/dev/null | grep -aE "^Epoch [0-9]+: +[0-9]+/1390|^Epoch [0-9]+: 100%" | awk "!seen[\$2]++ || /100%/" | tail -5 | cut -c1-120
echo "=== VALIDATION AP50 TREND ==="
grep -a "AP @ IoU=0.50" "$LOG" 2>/dev/null | tail -12
echo "=== VALIDATION SUMMARY TAIL ==="
grep -aE "AP @ IoU=0.75|mAP@0.5:0.95|epoch|[0-9]+/1390 \[" "$LOG" 2>/dev/null | tail -10 | cut -c1-160
echo "=== ERRORS ==="
grep -aE "Traceback|RuntimeError|OutOfMemory|NaN|nan|exit reason|Training time|TRAIN_EXIT|warn" "$LOG" 2>/dev/null | tail -6 | cut -c1-170
echo "=== FILES ==="
ls -lh --time-style="+%Y-%m-%d %H:%M" "$OUT" 2>&1 | head -20
echo "=== GPU ==="; nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader 2>&1
echo "=== PROCS ==="; ps aux | grep "tools/train/train.py" | grep -v grep | head -3 | cut -c1-170
'
