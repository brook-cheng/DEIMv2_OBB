#!/bin/bash
set -e
sshpass -p 'cx123456' scp -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  -o ConnectTimeout=15 /tmp/run90_dispatch_v3_remote.sh cx@192.168.1.168:/tmp/run90_dispatch_v3.sh
sshpass -p 'cx123456' ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  -o ConnectTimeout=15 cx@192.168.1.168 '
REPO=/home/cx/cx_dir/projects/model_research/deimv2_daod
tmux kill-session -t run90_dispatch 2>/dev/null || true
rm -rf "$REPO/outputs/dota15_cls6_s_fz_90ep" "$REPO/outputs/dota15_cls6_s_fz_d2_tinyformer_90ep" "$REPO/outputs/dota15_cls6_s_fz_d3_qrefiner_90ep"
chmod +x /tmp/run90_dispatch_v3.sh
rm -f /tmp/run90_dispatch.log
tmux new-session -d -s run90_dispatch "/tmp/run90_dispatch_v3.sh"
tmux set-option -t run90_dispatch remain-on-exit on
sleep 8
echo "=== TIME ==="; date
echo "=== TMUX ==="; tmux ls 2>&1
echo "=== PANE ==="; tmux list-panes -t run90_dispatch -F "dead=#{pane_dead} pid=#{pane_pid}" 2>&1
echo "=== LOG HEAD ==="; head -25 /tmp/run90_dispatch.log 2>&1
echo "=== GPU ==="; nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader
echo "=== OUT DIRS ==="; ls -d $REPO/outputs/*_90ep 2>&1
'
