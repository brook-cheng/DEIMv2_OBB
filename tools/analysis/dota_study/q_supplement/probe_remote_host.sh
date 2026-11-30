#!/bin/bash
# Read-only hardware probe on the REMOTE training server (192.168.1.165).
echo "=== HOSTNAME ==="
hostname
echo
echo "=== GPU ==="
nvidia-smi --query-gpu=index,name,memory.total,memory.used,memory.free,utilization.gpu --format=csv 2>/dev/null || echo "nvidia-smi failed"
echo
echo "=== GPU PROCESSES ==="
nvidia-smi --query-compute-apps=pid,used_memory --format=csv 2>/dev/null || true
echo
echo "=== DISK ==="
df -h / /home/cx /mnt/disk8t 2>/dev/null || true
echo
echo "=== MEMORY ==="
free -h
echo
echo "=== CPU ==="
nproc
echo
echo "=== TRAIN PATHS ==="
for p in /mnt/disk8t/cx_dir/data/datasets/DOTA-V1.5/split/train_1024/images \
         /mnt/disk8t/cx_dir/data/datasets/DOTA-V1.5/split/train_1024/labelTxt \
         /home/cx/cx_dir/projects/deimv2_daod/configs/custom_obb/dota15/sp_ft_rep3.yml \
         /home/cx/cx_dir/projects/deimv2_daod/outputs/dota15_sp_ft_rep3/best_stg2.pth \
         /home/cx/apps/miniconda3/envs/deimv2; do
    if [ -e "$p" ]; then echo "EXISTS  $p"; else echo "MISSING $p"; fi
done
echo
echo "=== REMOTE TOOLCHAIN ==="
which python; python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())" 2>&1 | head -5
