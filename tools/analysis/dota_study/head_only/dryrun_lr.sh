#!/bin/bash
source /home/cx/apps/miniconda3/etc/profile.d/conda.sh
conda activate deimv2
cd /mnt/d/cx/thired/deimv2_daod
export PYTHONPATH=/mnt/d/cx/thired/deimv2_daod
export DSH_REPO_ROOT=/mnt/d/cx/thired/deimv2_daod
export CUDA_VISIBLE_DEVICES=0
timeout 240 python tools/analysis/dota_study/head_only/train_head_only.py \
  --tuning outputs/dota15_sp_ft_rep3/best_stg2.pth \
  --output-dir /tmp/ho_dry2 --epoches 1 --lr 1e-4 2>&1 | grep -E 'head-only|Initial lr|freeze summary|learning rate'
