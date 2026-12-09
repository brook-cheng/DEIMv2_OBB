#!/bin/bash
sshpass -p 'cx123456' ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  -o ConnectTimeout=15 cx@192.168.1.168 '
echo "=== HOST / TIME ==="; hostname; date
echo "=== TMUX 0 (last 30 lines) ==="; tmux capture-pane -p -t 0 -S -30 2>&1 | tail -30
echo "=== train processes ==="; ps aux | grep -E "tools/train/train.py" | grep -v grep | head -8
echo "=== GPU ==="; nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv 2>&1 | head -8
echo "=== GPU procs ==="; nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv 2>&1 | head -10
echo "=== config batch/device ==="; grep -E "total_batch_size|epoches" ~/cx_dir/projects/model_research/deimv2_daod/configs/custom_obb/dota15/sp_ft_rep3_cls6_168.yml | head -5
echo "=== outputs ==="; ls -lh ~/cx_dir/projects/model_research/deimv2_daod/outputs/dota15_cls6/ 2>/dev/null | head -10
'
