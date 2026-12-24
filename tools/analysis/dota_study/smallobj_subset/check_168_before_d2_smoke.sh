#!/bin/bash
sshpass -p 'cx123456' ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  -o ConnectTimeout=15 cx@192.168.1.168 '
echo "=== HOST / TIME ==="; hostname; date
REPO=/home/cx/cx_dir/projects/model_research/deimv2_daod
cd "$REPO" || exit 1
echo "=== GIT ==="; git log -5 --oneline; echo "--- status ---"; git status --porcelain -uall | head -5
echo "=== FILES ==="; ls -l engine/deim/pbm_hybrid_encoder.py configs/custom_obb/dota15/s_fz_rep3_cls6_168_d2_tinyformer.yml test/contracts/test_direction2_tinyformer.py 2>&1
echo "=== GPU ==="; nvidia-smi --query-gpu=index,name,uuid,memory.used,memory.total,utilization.gpu --format=csv,noheader 2>&1
echo "=== GPU PROCS ==="; nvidia-smi --query-compute-apps=gpu_uuid,pid,used_gpu_memory --format=csv,noheader 2>&1 | head -10
echo "=== TMUX ==="; tmux ls 2>&1
echo "=== TRAIN PROCS ==="; ps aux | grep "tools/train/train.py" | grep -v grep | grep -E "d1_sch1|d1_sch2" | head -3 | cut -c1-180
echo "=== tinyformer out dir ==="; ls -ld outputs/dota15_cls6_s_fz_d2_tinyformer 2>&1
'
