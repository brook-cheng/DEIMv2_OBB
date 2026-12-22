#!/bin/bash
sshpass -p 'cx123456' ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  -o ConnectTimeout=15 cx@192.168.1.168 '
REPO=/home/cx/cx_dir/projects/model_research/deimv2_daod
LOG=$REPO/outputs/dota15_cls6_s_fz/train.log
echo "=== HOST / TIME ==="; hostname; date
echo "=== TMUX ==="; tmux ls 2>&1
tmux list-panes -t s_fz -F "pane_pid=#{pane_pid} dead=#{pane_dead} cmd=#{pane_current_command} exit=#{pane_dead_status}" 2>&1 | head -3
echo "=== LOG TAIL (clean lines) ==="
tr "\r" "\n" < "$LOG" | grep -vE "^Epoch [0-9]+: +[0-9]+%" | tail -25 | cut -c1-160
echo "=== last tqdm ==="
tr "\r" "\n" < "$LOG" | grep -E "^Epoch [0-9]+: +[0-9]+%" | tail -2 | cut -c1-160
echo "=== exit markers ==="
grep -aE "exit reason|Training time|TRAIN_EXIT|Traceback|OutOfMemory|early stopping" "$LOG" | tail -10 | cut -c1-160
echo "=== OUTPUT DIR ==="
ls -lh --time-style="+%Y-%m-%d %H:%M" "$REPO/outputs/dota15_cls6_s_fz" 2>&1 | head -20
echo "=== GPU ==="
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader 2>&1 | head -5
echo "=== TRAIN PROCS ==="
ps aux | grep -E "tools/train/train.py" | grep -v grep | head -5 | cut -c1-160
'
