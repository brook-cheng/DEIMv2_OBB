#!/bin/bash
set -e
sshpass -p 'cx123456' scp -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  -o ConnectTimeout=15 /tmp/run90_dispatch_remote.sh cx@192.168.1.168:/tmp/run90_dispatch.sh
sshpass -p 'cx123456' ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  -o ConnectTimeout=15 cx@192.168.1.168 '
tmux kill-session -t d2_redhf 2>/dev/null || true
tmux kill-session -t d3_qrefiner 2>/dev/null || true
chmod +x /tmp/run90_dispatch.sh
rm -f /tmp/run90_dispatch.log
tmux new-session -d -s run90_dispatch "/tmp/run90_dispatch.sh"
tmux set-option -t run90_dispatch remain-on-exit on
sleep 8
echo "=== TIME ==="; date
echo "=== TMUX ==="; tmux ls 2>&1
echo "=== PANE ==="; tmux list-panes -t run90_dispatch -F "dead=#{pane_dead} pid=#{pane_pid}" 2>&1
echo "=== DISPATCH LOG ==="; head -30 /tmp/run90_dispatch.log 2>&1
echo "=== GPU ==="; nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader
echo "=== OUT DIRS ==="; ls -d /home/cx/cx_dir/projects/model_research/deimv2_daod/outputs/*_90ep 2>&1
'
