#!/bin/bash
sshpass -p 'cx123456' ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  -o ConnectTimeout=15 cx@192.168.1.168 '
echo "=== HOST / TIME ==="; hostname; date
echo "=== config on 168 ==="
F=/home/cx/cx_dir/projects/model_research/deimv2_daod/configs/custom_obb/dota15/s_fz_rep3_cls6_168.yml
ls -l "$F" 2>&1 || echo "MISSING"
md5sum "$F" 2>/dev/null
grep -nE "hidden_dim|dim_feedforward|in_channels|feat_channels|stop_epoch|epoch:|warmup_iter|total_batch_size" "$F" 2>/dev/null | head -30
echo "=== GPU ==="
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv 2>&1 | head -7
echo "=== procs ==="
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_gpu_memory --format=csv 2>&1 | head -10
'
