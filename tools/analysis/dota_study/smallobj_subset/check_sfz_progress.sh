#!/bin/bash
sshpass -p 'cx123456' ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  -o ConnectTimeout=15 cx@192.168.1.168 '
REPO=/home/cx/cx_dir/projects/model_research/deimv2_daod
LOG=$REPO/outputs/dota15_cls6_s_fz/train.log
echo "=== TIME ==="; date
echo "=== tmux ==="; tmux ls 2>&1
echo "=== progress (last tqdm lines) ==="
tr "\r" "\n" < "$LOG" | grep -E "^Epoch |it/s|s/it" | tail -4 | cut -c1-200
echo "=== log size ==="; ls -l "$LOG" | awk "{print \$5}"
echo "=== GPU ==="; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader | sed -n "4p"
'
