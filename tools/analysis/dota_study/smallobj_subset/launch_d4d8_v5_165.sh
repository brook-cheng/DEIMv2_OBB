#!/bin/bash
# Run from 165 after the v5 script has been copied to /tmp/run_d4d8_v5_remote_168.sh.
# Neutralizes the old v4 watcher (no training children), then starts v5 on 168.
# The running v3 parent and all four stage-A training processes stay untouched.
set -e
sshpass -p 'cx123456' scp -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  -o ConnectTimeout=15 /tmp/run_d4d8_v5_remote_168.sh cx@192.168.1.168:/tmp/run_d4d8_v5.sh
sshpass -p 'cx123456' ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  -o ConnectTimeout=15 cx@192.168.1.168 '
set -e
REPO=/home/cx/cx_dir/projects/model_research/deimv2_daod
chmod +x /tmp/run_d4d8_v5.sh

# Stop the old v4 watcher. It currently has only a sleep child. SIGKILL is
# intentional: its EXIT trap must not restore the d1_sch1 hold file, because
# v3 has not yet reached its d1_sch1 skip attempt.
if tmux has-session -t run_d4d8_dispatch 2>/dev/null; then
  OLD_PID=$(tmux list-panes -t run_d4d8_dispatch -F "#{pane_pid}" | head -1)
  echo "OLD_V4_PID=$OLD_PID"
  ps -o pid,ppid,pgid,stat,cmd -p "$OLD_PID"
  # Safety: refuse to kill if anything other than sleep is a child.
  BAD=$(ps -o comm= --ppid "$OLD_PID" | grep -Ev "^sleep$" | wc -l)
  if [ "$BAD" -ne 0 ]; then
    echo "ABORT: old v4 has unexpected children; refusing to kill"
    ps -o pid,ppid,stat,cmd --ppid "$OLD_PID"
    exit 1
  fi
  kill -9 "$OLD_PID"
  sleep 2
  # The old v4 was started with remain-on-exit, so its dead pane keeps the
  # session listed. Remove that dead session (only a sleep child remains).
  tmux kill-session -t run_d4d8_dispatch 2>/dev/null || true
  sleep 1
  if tmux has-session -t run_d4d8_dispatch 2>/dev/null; then
    echo "ABORT: old v4 tmux session still present after kill"
    tmux list-panes -t run_d4d8_dispatch -F "dead=#{pane_dead} pid=#{pane_pid}" || true
    exit 1
  else
    echo "OLD_V4_KILLED_AND_SESSION_REMOVED"
  fi
fi

if tmux has-session -t run_d4d8_v5 2>/dev/null; then
  echo "run_d4d8_v5 already exists; refusing to relaunch"
  exit 0
fi
if tmux has-session -t run_d4d8_dispatch 2>/dev/null; then
  echo "ABORT: old v4 session still exists"
  exit 1
fi
rm -f /tmp/run_d4d8_v5.log /tmp/run_d4d8_v5.failures /tmp/run_d4d8_v5.done /tmp/run_d4d8_v5_status.log
tmux new-session -d -s run_d4d8_v5 "/tmp/run_d4d8_v5.sh"
tmux set-option -t run_d4d8_v5 remain-on-exit on
sleep 6
echo "=== TIME ==="; date
echo "=== TMUX ==="; tmux ls 2>&1
echo "=== V5 PANE ==="; tmux list-panes -t run_d4d8_v5 -F "dead=#{pane_dead} pid=#{pane_pid}" 2>&1
echo "=== V5 LOG HEAD ==="; head -25 /tmp/run_d4d8_v5.log 2>&1
echo "=== V5 STATUS ==="; cat /tmp/run_d4d8_v5_status.log 2>&1
echo "=== CONFIG HOLD STATE ==="
for f in d1_sch1 d2_redhf; do
  cfg="$REPO/configs/custom_obb/dota15/s_fz_rep3_cls6_168_${f}.yml"
  [ -e "$cfg" ] && echo "$f CFG_PRESENT" || echo "$f CFG_HELD"
done
ls -l /tmp/d1_sch1_skip_hold.yml /tmp/d2_redhf_skip_hold.yml 2>&1
echo "=== V3 STILL RUNNING ==="; tmux list-panes -t run90_dispatch -F "dead=#{pane_dead} pid=#{pane_pid}" 2>&1 | head -1
'
