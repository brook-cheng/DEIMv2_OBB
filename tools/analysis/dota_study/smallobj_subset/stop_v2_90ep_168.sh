#!/bin/bash
sshpass -p 'cx123456' ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  -o ConnectTimeout=15 cx@192.168.1.168 '
REPO=/home/cx/cx_dir/projects/model_research/deimv2_daod
echo "=== BEFORE $(date) ==="
ps -eo pid,user,etime,cmd | grep "tools/train/train.py" | grep -v grep | grep "_90ep" | cut -c1-130
tmux kill-session -t run90_dispatch 2>/dev/null || true
pkill -INT -u cx -f "_90ep"
sleep 8
LEFT=$(ps -eo pid,user,cmd | grep "tools/train/train.py" | grep -v grep | grep "_90ep")
if [ -n "$LEFT" ]; then echo "SIGINT left:"; echo "$LEFT" | cut -c1-120; pkill -TERM -u cx -f "_90ep"; sleep 5; fi
LEFT2=$(ps -eo pid,user,cmd | grep "tools/train/train.py" | grep -v grep | grep "_90ep")
if [ -n "$LEFT2" ]; then echo "TERM left:"; echo "$LEFT2" | cut -c1-120; pkill -KILL -u cx -f "_90ep"; sleep 3; fi
echo "=== AFTER $(date) ==="
ps -eo pid,user,etime,cmd | grep "tools/train/train.py" | grep -v grep | cut -c1-130
echo "=== 90ep dirs ==="; ls -ld $REPO/outputs/*_90ep 2>/dev/null
echo "=== pth in 90ep dirs ==="; find $REPO/outputs -maxdepth 2 -path "*_90ep/*.pth" -print 2>/dev/null | head
echo "=== GPU ==="; nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader
'
