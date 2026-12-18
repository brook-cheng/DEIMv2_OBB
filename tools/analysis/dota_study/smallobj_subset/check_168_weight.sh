#!/bin/bash
sshpass -p 'cx123456' ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  -o ConnectTimeout=15 cx@192.168.1.168 '
cd /home/cx/cx_dir/projects/model_research/deimv2_daod
echo "=== ckpts dir ==="
ls -lh ./ckpts/*.pth 2>&1 | head -12
echo "=== 08c60483 present? ==="
ls -l ./ckpts/dinov3_vits16_pretrain_lvd1689m-08c60483.pth 2>&1 || echo WEIGHT_MISSING
echo "=== GPU now ==="
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader 2>&1 | head -5
'
