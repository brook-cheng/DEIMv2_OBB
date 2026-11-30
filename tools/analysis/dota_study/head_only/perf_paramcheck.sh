#!/bin/bash
cd /mnt/disk8t/cx_dir/projects/deimv2_daod
LOG=outputs/head_only_bs8/train.log
echo "=== param accounting lines ==="
grep -nE 'Total Training Params|trainable parameters|non-trainable' "$LOG" | head -10
echo "=== check what 10.55M might be ==="
grep -n '10.55' "$LOG" | head -3
echo "=== val frequency config ==="
grep -nE 'eval_epoch|val_epoch|eval_interval|test_epoch|checkpoint_freq|eval_freq' configs/custom_obb/dota15/sp_ft_rep3.yml configs/custom_obb/runtime.yml 2>/dev/null | head -20
