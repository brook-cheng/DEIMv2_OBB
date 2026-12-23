#!/bin/bash
sshpass -p 'cx123456' ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  -o ConnectTimeout=15 cx@192.168.1.168 '
echo "=== HOST / TIME ==="; hostname; date
cd /home/cx/cx_dir/projects/model_research/deimv2_daod || exit 1
echo "=== GIT ==="
git branch -vv 2>&1 | head -10
git log -3 --oneline
echo "--- status ---"
git status --porcelain -uall | head -20
echo "--- remotes ---"
git remote -v | head -6
echo "--- dev_sod refs ---"
git show-ref | grep -E "dev_sod|dev$" | head -10
echo "--- config url ---"
git config --get remote.origin.url
echo "=== GPU ==="
nvidia-smi --query-gpu=index,name,uuid,memory.used,memory.total,utilization.gpu --format=csv 2>&1 | head -7
echo "=== GPU PROCS ==="
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_gpu_memory --format=csv,noheader 2>&1 | head -8
echo "=== TMUX ==="
tmux ls 2>&1
echo "=== TRAIN PROCS ==="
ps aux | grep -E "tools/train/train.py|torchrun" | grep -v grep | head -5 | cut -c1-160
echo "=== new config on 168? ==="
ls -l configs/custom_obb/dota15/s_fz_rep3_cls6_168_d1_sch1.yml engine/deim/resizer_net.py 2>&1
'
