#!/bin/bash
sshpass -p 'cx123456' ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  -o ConnectTimeout=15 cx@192.168.1.168 '
echo "=== HOST / TIME ==="; hostname; date
REPO=/home/cx/cx_dir/projects/model_research/deimv2_daod
cd "$REPO" || exit 1
echo "=== git ==="; git log -2 --oneline; git status --porcelain -uall | head -5
echo "=== GPU ==="
nvidia-smi --query-gpu=index,name,uuid,memory.used,memory.total,utilization.gpu --format=csv 2>&1 | head -7
echo "=== GPU PROCS ==="
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_gpu_memory --format=csv,noheader 2>&1 | head -10
echo "=== TMUX ==="; tmux ls 2>&1
tmux list-panes -t d1_sch1 -F "d1_sch1 dead=#{pane_dead} pid=#{pane_pid}" 2>&1 | head -2
echo "=== sch2 output dir ==="
ls -ld outputs/dota15_cls6_s_fz_d1_sch2 2>&1
echo "=== config ==="
ls -l configs/custom_obb/dota15/s_fz_rep3_cls6_168_d1_sch2.yml 2>&1
echo "=== DISK ==="; df -h /data | tail -1
echo "=== TRAIN PROCS ==="; ps aux | grep "tools/train/train.py" | grep -v grep | head -3 | cut -c1-200
'
