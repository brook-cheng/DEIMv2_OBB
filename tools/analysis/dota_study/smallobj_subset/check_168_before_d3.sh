#!/bin/bash
sshpass -p 'cx123456' ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  -o ConnectTimeout=15 cx@192.168.1.168 '
echo "=== TIME ==="; date
echo "=== GPU ==="; nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader
echo "=== GPU PROCS ==="; nvidia-smi --query-compute-apps=gpu_uuid,pid,used_gpu_memory --format=csv,noheader | head -8
echo "=== GIT ==="; cd /home/cx/cx_dir/projects/model_research/deimv2_daod && git log -3 --oneline && git log --oneline --all | grep -m1 b0adaa9 && git status --porcelain -uall | head -5
echo "=== files ==="; ls -l engine/deim/query_refiner.py configs/custom_obb/dota15/s_fz_rep3_cls6_168_d3_qrefiner.yml test/contracts/test_direction3_query_refiner.py
echo "=== out dirs ==="; ls -ld outputs/dota15_cls6_s_fz_d3_qrefiner 2>&1
echo "=== tmux ==="; tmux list-panes -t d2_redhf -F "d2_redhf dead=#{pane_dead} pid=#{pane_pid}" | head -1
'
