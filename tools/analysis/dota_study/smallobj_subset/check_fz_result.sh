#!/bin/bash
sshpass -p 'cx123456' ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  -o ConnectTimeout=15 cx@192.168.1.168 '
echo "=== HOST / TIME ==="; hostname; date
echo "=== fz output dir ==="
D=/home/cx/cx_dir/projects/model_research/deimv2_daod/outputs/dota15_cls6_sp_fz
ls -lh "$D" 2>&1 | head -15
echo "=== fz last epoch / final val ==="
tail -30 "$D/train.log" 2>/dev/null | grep -E "Epoch [0-9]+|Training Summary|exit reason|Training time|AP @ IoU|mAP|Validation" | tail -12 | cut -c1-140
echo "=== GPU ==="
nvidia-smi --query-gpu=index,name,uuid,memory.used,memory.total,utilization.gpu --format=csv 2>&1 | head -7
echo "=== procs ==="
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_gpu_memory --format=csv 2>&1 | head -10
'
