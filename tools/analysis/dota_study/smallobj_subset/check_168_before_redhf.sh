#!/bin/bash
sshpass -p 'cx123456' ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  -o ConnectTimeout=15 cx@192.168.1.168 '
echo "=== HOST / TIME ==="; hostname; date
REPO=/home/cx/cx_dir/projects/model_research/deimv2_daod
cd "$REPO" || exit 1
echo "=== GIT ==="; git log -4 --oneline; git status --porcelain -uall | head -5
echo "=== redhf files ==="; ls -l engine/deim/redhf.py configs/custom_obb/dota15/s_fz_rep3_cls6_168_d2_redhf.yml test/contracts/test_direction2_redhf.py 2>&1
echo "=== GPU ==="; nvidia-smi --query-gpu=index,name,uuid,memory.used,memory.total,utilization.gpu --format=csv,noheader 2>&1
echo "=== GPU PROCS ==="; nvidia-smi --query-compute-apps=gpu_uuid,pid,used_gpu_memory --format=csv,noheader 2>&1 | head -12
echo "=== TMUX ==="; tmux ls 2>&1
for s in d1_sch2 d2_tinyformer; do echo "-- $s --"; tmux list-panes -t $s -F "dead=#{pane_dead} exit=#{pane_dead_status}" 2>&1 | head -1; done
echo "=== TRAIN PROCS ==="; ps aux | grep "tools/train/train.py" | grep -v grep | grep -E "d1_sch1|d1_sch2|d2_tinyformer|redhf" | head -4 | cut -c1-190
echo "=== latest logs ==="
for d in dota15_cls6_s_fz_d1_sch2 dota15_cls6_s_fz_d2_tinyformer; do echo "-- $d --"; tr "\r" "\n" < outputs/$d/train.log 2>/dev/null | grep -aE "^Epoch [0-9]+:" | tail -1 | cut -c1-150; grep -aE "exit reason|Training time" outputs/$d/train.log 2>/dev/null | tail -2; done
echo "=== redhf output dir? ==="; ls -ld outputs/dota15_cls6_s_fz_d2_redhf 2>&1
'
