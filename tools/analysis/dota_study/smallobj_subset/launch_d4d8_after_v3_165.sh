#!/bin/bash
# Run from 165 (or copy its two scp/ssh blocks). Installs the already-tested
# D4-D8 watcher on 168 without touching run90_dispatch or any training output.
set -e
sshpass -p 'cx123456' scp -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  -o ConnectTimeout=15 /tmp/run_d4d8_after_v3_remote.sh cx@192.168.1.168:/tmp/run_d4d8_after_v3.sh
sshpass -p 'cx123456' ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  -o ConnectTimeout=15 cx@192.168.1.168 '
set -e
REPO=/home/cx/cx_dir/projects/model_research/deimv2_daod
chmod +x /tmp/run_d4d8_after_v3.sh
if tmux has-session -t run_d4d8_dispatch 2>/dev/null; then
  echo "run_d4d8_dispatch already exists; refusing to relaunch"
  tmux list-panes -t run_d4d8_dispatch -F "dead=#{pane_dead} pid=#{pane_pid}"
  exit 0
fi
rm -f /tmp/run_d4d8_dispatch.log /tmp/run_d4d8_dispatch.failures /tmp/run_d4d8_dispatch.done
tmux new-session -d -s run_d4d8_dispatch "/tmp/run_d4d8_after_v3.sh"
tmux set-option -t run_d4d8_dispatch remain-on-exit on
sleep 3
echo "=== TIME ==="; date
echo "=== TMUX ==="; tmux ls 2>&1
echo "=== WATCHER PANE ==="; tmux list-panes -t run_d4d8_dispatch -F "dead=#{pane_dead} pid=#{pane_pid}" 2>&1
echo "=== WATCHER LOG HEAD ==="; head -20 /tmp/run_d4d8_dispatch.log 2>&1
echo "=== V3 STILL RUNNING ==="; tmux list-panes -t run90_dispatch -F "dead=#{pane_dead} pid=#{pane_pid}" 2>&1 | head -1
'