#!/bin/bash
source /home/cx/apps/miniconda3/etc/profile.d/conda.sh
conda activate deimv2
cd /mnt/d/cx/thired/deimv2_daod
echo "=== GPU ==="
nvidia-smi --query-gpu=name,memory.used,memory.free --format=csv
echo "=== files ==="
ls -lh outputs/dota15_sp_ft_rep3/best_stg2.pth configs/custom_obb/dota15/sp_ft_rep3.yml
ls -ld /mnt/d/project_data/public/DOTA-V1.5/split/val_1024/images
echo "=== npy cache ==="
ls -ld /mnt/d/project_data/public/DOTA-V1.5/split/val_1024/images_npy 2>/dev/null || echo "no npy cache"
