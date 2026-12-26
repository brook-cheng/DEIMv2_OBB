#!/bin/bash
sshpass -p 'cx123456' ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  -o ConnectTimeout=15 cx@192.168.1.168 '
echo "=== BEFORE $(date) ==="
ps -eo pid,user,etime,cmd | grep -E "tools/train/train.py" | grep -v grep | cut -c1-170
# stop the two old 50-epoch runs by their config names (only user cx)
pkill -INT -u cx -f "s_fz_rep3_cls6_168_d2_redhf_bs4.yml"
pkill -INT -u cx -f "s_fz_rep3_cls6_168_d3_qrefiner.yml"
sleep 8
LEFT=$(ps -eo pid,user,cmd | grep "tools/train/train.py" | grep -v grep | grep -E "d2_redhf_bs4|d3_qrefiner")
if [ -n "$LEFT" ]; then
  echo "SIGINT left procs, sending TERM:"
  echo "$LEFT" | cut -c1-160
  pkill -TERM -u cx -f "s_fz_rep3_cls6_168_d2_redhf_bs4.yml"
  pkill -TERM -u cx -f "s_fz_rep3_cls6_168_d3_qrefiner.yml"
  sleep 5
fi
LEFT2=$(ps -eo pid,user,cmd | grep "tools/train/train.py" | grep -v grep | grep -E "d2_redhf_bs4|d3_qrefiner")
if [ -n "$LEFT2" ]; then
  echo "left after TERM, sending KILL:"
  echo "$LEFT2" | cut -c1-160
  pkill -KILL -u cx -f "s_fz_rep3_cls6_168_d2_redhf_bs4.yml"
  pkill -KILL -u cx -f "s_fz_rep3_cls6_168_d3_qrefiner.yml"
  sleep 3
fi
tmux kill-session -t d2_redhf 2>/dev/null || true
tmux kill-session -t d3_qrefiner 2>/dev/null || true
sleep 2
echo "=== AFTER $(date) ==="
ps -eo pid,user,etime,cmd | grep -E "tools/train/train.py" | grep -v grep | cut -c1-170
echo "=== TMUX ==="; tmux ls 2>&1
echo "=== GPU ==="; nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader
echo "=== GPU APPS ==="; nvidia-smi --query-compute-apps=gpu_uuid,pid,used_gpu_memory --format=csv,noheader | head -12
'
