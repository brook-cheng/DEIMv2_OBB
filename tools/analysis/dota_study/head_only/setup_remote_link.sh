#!/bin/bash
echo "=== /mnt/d ==="
ls -ld /mnt/d 2>/dev/null || echo "NO /mnt/d"
echo "=== project_data ==="
ls -ld /mnt/d/project_data 2>/dev/null || echo "NO project_data"
echo "=== actual data ==="
ls -ld /mnt/disk8t/cx_dir/data/datasets/DOTA-V1.5/split/val_1024/images
echo "=== try create symlink ==="
mkdir -p /mnt/d 2>&1
ln -sfn /mnt/disk8t/cx_dir/data/datasets /mnt/d/project_data 2>&1 || echo "ln failed"
ls -ld /mnt/d/project_data 2>/dev/null
ls /mnt/d/project_data/DOTA-V1.5/split/val_1024/images | head -2
