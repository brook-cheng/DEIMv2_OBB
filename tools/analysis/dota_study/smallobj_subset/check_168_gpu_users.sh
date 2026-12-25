#!/bin/bash
sshpass -p 'cx123456' ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  -o ConnectTimeout=15 cx@192.168.1.168 '
echo "=== HOST / TIME ==="; hostname; date
echo "=== GPU SUMMARY ==="
nvidia-smi --query-gpu=index,name,uuid,memory.used,memory.total,utilization.gpu --format=csv,noheader
echo "=== GPU -> PID ==="
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_gpu_memory --format=csv,noheader
echo "=== PROCESS DETAILS ==="
for pid in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | sort -u); do
  echo "--- PID $pid ---"
  ps -p $pid -o pid,user,etime,pcpu,pmem,cmd --no-headers 2>/dev/null | cut -c1-260
  cwd=$(readlink /proc/$pid/cwd 2>/dev/null || echo "?")
  echo "  cwd: $cwd"
done
echo "=== who ==="; who 2>/dev/null | head -10
echo "=== our tmux ==="
tmux list-panes -t d1_sch1 -F "d1_sch1 dead=#{pane_dead} pid=#{pane_pid}" 2>/dev/null | head -1
tmux list-panes -t d1_sch2 -F "d1_sch2 dead=#{pane_dead} pid=#{pane_pid}" 2>/dev/null | head -1
tmux list-panes -t d2_tinyformer -F "d2_tinyformer dead=#{pane_dead} pid=#{pane_pid}" 2>/dev/null | head -1
'
