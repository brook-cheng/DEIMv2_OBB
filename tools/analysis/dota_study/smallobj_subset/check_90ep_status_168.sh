#!/bin/bash
sshpass -p 'cx123456' ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  -o ConnectTimeout=15 cx@192.168.1.168 '
REPO=/home/cx/cx_dir/projects/model_research/deimv2_daod
echo "=== TIME ==="; date
echo "=== TMUX ==="; tmux list-panes -t run90_dispatch -F "run90_dispatch dead=#{pane_dead} pid=#{pane_pid}" 2>&1 | head -1
echo "=== GPU ==="; nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader
echo "=== TRAIN PROCS ==="; ps -eo pid,etime,cmd | grep "tools/train/train.py" | grep -v grep | grep -E "_90ep" | head -8 | cut -c1-170
echo "=== RUN STATUS ==="
for d in dota15_cls6_s_fz_90ep dota15_cls6_s_fz_d1_sch1_90ep dota15_cls6_s_fz_d1_sch2_90ep dota15_cls6_s_fz_d2_tinyformer_90ep dota15_cls6_s_fz_d2_redhf_90ep dota15_cls6_s_fz_d3_qrefiner_90ep; do
  echo "-- $d"
  LOG=$REPO/outputs/$d/train.log
  if [ -f "$LOG" ]; then
    tr "\r" "\n" < "$LOG" | grep -aE "^Epoch [0-9]+:" | tail -1 | cut -c1-160
    grep -aE "exit reason|Training time|TRAIN_EXIT|Traceback|Error|OutOfMemory|Comet ML initialized|Comet ML init failed" "$LOG" | tail -4 | cut -c1-180
  else echo "no train.log yet"; fi
  if [ -f "$REPO/outputs/$d/log.txt" ]; then
    tail -1 "$REPO/outputs/$d/log.txt" | python3 -c "import sys,json; d=json.loads(sys.stdin.read()); print(\"log: epoch\",d.get(\"epoch\"),\"AP50\",round(d.get(\"test_AP50\",0)*100,2),\"AP75\",round(d.get(\"test_AP75\",0)*100,2),\"mAP\",round(d.get(\"test_mAP50_95\",0)*100,2),\"seen\",d.get(\"test_seen\"))" 2>/dev/null || true
  fi
done
echo "=== DISPATCH TAIL ==="; tail -12 /tmp/run90_dispatch.log 2>/dev/null | cut -c1-200
'
