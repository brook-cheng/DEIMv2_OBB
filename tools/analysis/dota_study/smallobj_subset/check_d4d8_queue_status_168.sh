#!/bin/bash
# Run on 168 (directly or through 165): read-only status of the D4-D8 watcher.
REPO=/home/cx/cx_dir/projects/model_research/deimv2_daod
echo "=== TIME ==="; date "+%F %T"
echo "=== WATCHER TMUX ==="; tmux list-panes -t run_d4d8_dispatch -F "run_d4d8_dispatch dead=#{pane_dead} pid=#{pane_pid}" 2>&1 | head -1
echo "=== DONE FILE ==="; cat /tmp/run_d4d8_dispatch.done 2>&1
echo "=== WATCHER LOG TAIL ==="; tail -n 12 /tmp/run_d4d8_dispatch.log 2>&1 | cut -c1-220
echo "=== D4D8 PROCS ==="; ps -eo pid,etime,cmd | grep "tools/train/train.py" | grep -v grep | grep -E "d4_gauss|d5_dpgs|d6_tasi|d7_hfsp|d8_fbrt" | cut -c1-190
echo "=== D4D8 RUN STATUS ==="
for d in dota15_cls6_s_fz_d4_gauss_90ep dota15_cls6_s_fz_d5_dpgs_90ep dota15_cls6_s_fz_d6_tasi_90ep dota15_cls6_s_fz_d7_hfsp_90ep dota15_cls6_s_fz_d8_fbrt_90ep; do
  echo "-- $d"
  LOG="$REPO/outputs/$d/train.log"
  if [ -f "$LOG" ]; then
    tr "\r" "\n" < "$LOG" | grep -aE "^Epoch [0-9]+:" | tail -1 | cut -c1-150
    grep -aE "TRAIN_EXIT|Traceback|Error|OutOfMemory|Comet ML initialized|Comet ML init failed" "$LOG" | tail -3 | cut -c1-170
  else
    echo "no train.log yet"
  fi
done
