#!/bin/bash
# Run from 165. Installs the v4 D4-D8 dispatcher on 168 without touching the
# running run90_dispatch session or any training output.
set -e
sshpass -p 'cx123456' scp -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  -o ConnectTimeout=15 /tmp/run_d4d8_v4_remote_168.sh cx@192.168.1.168:/tmp/run_d4d8_v4.sh
sshpass -p 'cx123456' ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  -o ConnectTimeout=15 cx@192.168.1.168 '
set -e
REPO=/home/cx/cx_dir/projects/model_research/deimv2_daod
chmod +x /tmp/run_d4d8_v4.sh
if tmux has-session -t run_d4d8_dispatch 2>/dev/null; then
  echo "run_d4d8_dispatch already exists; refusing to relaunch"
  tmux list-panes -t run_d4d8_dispatch -F "dead=#{pane_dead} pid=#{pane_pid}"
  exit 0
fi
rm -f /tmp/run_d4d8_dispatch.log /tmp/run_d4d8_dispatch.failures /tmp/run_d4d8_dispatch.done /tmp/run_d4d8_status.log
tmux new-session -d -s run_d4d8_dispatch "/tmp/run_d4d8_v4.sh"
tmux set-option -t run_d4d8_dispatch remain-on-exit on
sleep 3
echo "=== TIME ==="; date
echo "=== TMUX ==="; tmux ls 2>&1
echo "=== WATCHER PANE ==="; tmux list-panes -t run_d4d8_dispatch -F "dead=#{pane_dead} pid=#{pane_pid}" 2>&1
echo "=== WATCHER LOG HEAD ==="; head -20 /tmp/run_d4d8_dispatch.log 2>&1
echo "=== WATCHER STATUS ==="; cat /tmp/run_d4d8_status.log 2>&1
echo "=== D1_SCH1 CONFIG / HOLD ==="
if [ -e "$REPO/configs/custom_obb/dota15/s_fz_rep3_cls6_168_d1_sch1.yml" ]; then echo CFG_PRESENT; else echo CFG_HELD; fi
ls -l /tmp/d1_sch1_skip_hold.yml 2>&1
echo "=== V3 STILL RUNNING ==="; tmux list-panes -t run90_dispatch -F "dead=#{pane_dead} pid=#{pane_pid}" 2>&1 | head -1
'
