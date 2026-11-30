#!/bin/bash
cd /mnt/disk8t/cx_dir/projects/deimv2_daod
LOG=outputs/head_only_bs8/train.log
echo "=== around epoch0 end / validation ==="
sed -n '90,125p' "$LOG" | cut -c1-180
echo "=== dataloader workers / cache ==="
grep -nE 'num_workers|cache_images|cache_ram' configs/custom_obb/dota15/sp_ft_rep3.yml | head -20
