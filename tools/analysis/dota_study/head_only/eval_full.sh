#!/bin/bash
set -e
cd /mnt/disk8t/cx_dir/projects/deimv2_daod
source /home/cx/miniconda3/etc/profile.d/conda.sh
conda activate deimv2
export PYTHONPATH=/mnt/disk8t/cx_dir/projects/deimv2_daod:/mnt/disk8t/cx_dir/projects/deimv2_daod/tools/analysis/dota_study/smallobj_infer
export DSH_REPO_ROOT=/mnt/disk8t/cx_dir/projects/deimv2_daod
IMG=/mnt/disk8t/cx_dir/data/datasets/DOTA-V1.5/split/val_1024/images
GT=/mnt/disk8t/cx_dir/data/datasets/DOTA-V1.5/split/val_1024/labelTxt
echo "=== FULL eval: original checkpoint ==="
date
CUDA_VISIBLE_DEVICES=1 python /tmp/eval_checkpoint_ap.py \
  --ckpt outputs/dota15_sp_ft_rep3/best_stg2.pth --name full_orig \
  --img-dir "$IMG" --gt-dir "$GT" --device cuda:0 2>&1 | grep -E 'full_orig|wrote'
echo "=== FULL eval: head-only checkpoint ==="
date
CUDA_VISIBLE_DEVICES=1 python /tmp/eval_checkpoint_ap.py \
  --ckpt outputs/head_only_final/last.pth --name full_headonly \
  --img-dir "$IMG" --gt-dir "$GT" --device cuda:0 2>&1 | grep -E 'full_headonly|wrote'
echo "=== DONE ==="
date
