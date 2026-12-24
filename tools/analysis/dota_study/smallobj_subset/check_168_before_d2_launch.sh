#!/bin/bash
sshpass -p 'cx123456' ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  -o ConnectTimeout=15 cx@192.168.1.168 '
echo "=== HOST / TIME ==="; hostname; date
REPO=/home/cx/cx_dir/projects/model_research/deimv2_daod
cd "$REPO" || exit 1
echo "=== GIT ==="; git log -2 --oneline; git status --porcelain -uall | head -5
echo "=== GPU ==="
nvidia-smi --query-gpu=index,name,uuid,memory.used,memory.total,utilization.gpu --format=csv 2>&1 | head -7
echo "=== GPU PROCS ==="
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_gpu_memory --format=csv,noheader 2>&1 | head -10
echo "=== TMUX ==="; tmux ls 2>&1
for s in d1_sch1 d1_sch2; do echo "-- $s --"; tmux list-panes -t $s -F "dead=#{pane_dead} pid=#{pane_pid} exit=#{pane_dead_status}" 2>&1 | head -1; done
echo "=== output dirs ==="
ls -ld outputs/dota15_cls6_s_fz_d2_tinyformer 2>&1
echo "=== train procs ==="; ps aux | grep "tools/train/train.py" | grep -v grep | grep -E "d1_sch1|d1_sch2|d2_tinyformer" | head -4 | cut -c1-190
echo "=== d1_sch1 log tail ==="
tr "\r" "\n" < outputs/dota15_cls6_s_fz_d1_sch1/train.log 2>/dev/null | grep -aE "^Epoch |exit reason|Training time" | tail -2 | cut -c1-180
'
