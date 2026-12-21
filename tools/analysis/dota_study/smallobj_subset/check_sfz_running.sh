#!/bin/bash
sshpass -p 'cx123456' ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  -o ConnectTimeout=15 cx@192.168.1.168 '
REPO=/home/cx/cx_dir/projects/model_research/deimv2_daod
echo "=== TIME ==="; date
echo "=== TMUX ==="; tmux ls 2>&1; tmux list-panes -t s_fz -F "#{pane_pid} dead=#{pane_dead} cmd=#{pane_current_command}" 2>&1
echo "=== LOG TAIL ==="
tail -25 "$REPO/outputs/dota15_cls6_s_fz/train.log" 2>/dev/null | cut -c1-160
echo "=== LOG SIZE ==="; ls -l "$REPO/outputs/dota15_cls6_s_fz/train.log" 2>/dev/null
echo "=== GPU ==="; nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader 2>&1
echo "=== GPU3 PROCS ==="; nvidia-smi --query-compute-apps=gpu_uuid,pid,used_gpu_memory --format=csv,noheader 2>&1 | head -8
'
