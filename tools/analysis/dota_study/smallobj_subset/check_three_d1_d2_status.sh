#!/bin/bash
sshpass -p 'cx123456' ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  -o ConnectTimeout=15 cx@192.168.1.168 '
REPO=/home/cx/cx_dir/projects/model_research/deimv2_daod
echo "=== HOST / TIME ==="; hostname; date
echo "=== TMUX ==="; tmux ls 2>&1
for pair in "d1_sch1:dota15_cls6_s_fz_d1_sch1" "d1_sch2:dota15_cls6_s_fz_d1_sch2" "d2_tinyformer:dota15_cls6_s_fz_d2_tinyformer"; do
  s=${pair%%:*}; d=${pair##*:}
  OUT=$REPO/outputs/$d; LOG=$OUT/train.log
  echo "############ $s ($d) ############"
  tmux list-panes -t $s -F "pane_pid=#{pane_pid} dead=#{pane_dead} cmd=#{pane_current_command} exit=#{pane_dead_status}" 2>&1 | head -1
  echo "--- last tqdm ---"
  tr "\r" "\n" < "$LOG" 2>/dev/null | grep -aE "^Epoch [0-9]+:" | tail -1 | cut -c1-230
  echo "--- last validation summary values (last 2 epochs) ---"
  grep -aE "AP @ IoU=0.50|AP @ IoU=0.75|mAP@0.5:0.95" "$LOG" 2>/dev/null | tail -6
  echo "--- exit/errors ---"
  grep -aE "exit reason|Training time|TRAIN_EXIT|Traceback|RuntimeError|OutOfMemory|EarlyStopping" "$LOG" 2>/dev/null | tail -4 | cut -c1-160
  echo "--- files ---"
  ls -lh --time-style="+%Y-%m-%d %H:%M" "$OUT" 2>&1 | grep -E "pth|log.txt|train.log" | head -12
done
echo "=== GPU ==="; nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader 2>&1
echo "=== PROCS ==="; ps aux | grep "tools/train/train.py" | grep -v grep | grep -E "d1_sch1|d1_sch2|d2_tinyformer" | cut -c1-190 | head -6
'
