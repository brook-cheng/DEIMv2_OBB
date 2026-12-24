#!/bin/bash
sshpass -p 'cx123456' ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  -o ConnectTimeout=15 cx@192.168.1.168 '
REPO=/home/cx/cx_dir/projects/model_research/deimv2_daod
echo "=== HOST / TIME ==="; hostname; date
echo "=== TMUX ==="; tmux ls 2>&1
for s in d1_sch1 d1_sch2; do
  echo "############ $s ############"
  if [ "$s" = "d1_sch1" ]; then OUT=$REPO/outputs/dota15_cls6_s_fz_d1_sch1; else OUT=$REPO/outputs/dota15_cls6_s_fz_d1_sch2; fi
  LOG=$OUT/train.log
  tmux list-panes -t $s -F "pane_pid=#{pane_pid} dead=#{pane_dead} cmd=#{pane_current_command} exit=#{pane_dead_status}" 2>&1 | head -2
  echo "--- last tqdm ---"
  tr "\r" "\n" < "$LOG" 2>/dev/null | grep -aE "^Epoch [0-9]+:" | tail -1 | cut -c1-230
  echo "--- last 6 validation summaries (AP50 / AP75 / mAP / P / R / F1) ---"
  grep -aE "AP @ IoU=0.50|AP @ IoU=0.75|mAP@0.5:0.95|Precision \(max-F1\)|Recall    \(max-F1\)|F1        \(max-F1\)" "$LOG" 2>/dev/null | tail -12
  echo "--- exit/error ---"
  grep -aE "exit reason|Training time|TRAIN_EXIT|Traceback|RuntimeError|OutOfMemory|EarlyStopping" "$LOG" 2>/dev/null | tail -4 | cut -c1-160
  echo "--- pane tail ---"
  tmux capture-pane -p -t $s -S -4 2>&1 | tail -4 | cut -c1-160
  echo "--- files ---"
  ls -lh --time-style="+%Y-%m-%d %H:%M" "$OUT" 2>&1 | grep -E "pth|log.txt|train.log" | head -12
done
echo "=== GPU ==="; nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader 2>&1
echo "=== PROCS ==="; ps aux | grep "tools/train/train.py" | grep -v grep | grep -E "d1_sch1|d1_sch2" | head -6 | cut -c1-190
'
