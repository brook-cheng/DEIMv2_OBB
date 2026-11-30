#!/bin/bash
set -e
cd /mnt/disk8t/cx_dir/projects/deimv2_daod
source /home/cx/miniconda3/etc/profile.d/conda.sh
conda activate deimv2
mkdir -p outputs/head_only_rep3
echo "=== launch head-only training on GPU 1 ==="
echo "cwd: $(pwd)"
echo "time: $(date)"
REPO_ROOT=/mnt/disk8t/cx_dir/projects/deimv2_daod
CUDA_VISIBLE_DEVICES=1 PYTHONPATH="$REPO_ROOT" DSH_REPO_ROOT="$REPO_ROOT" \
  nohup python tools/analysis/dota_study/head_only/train_head_only.py \
  --tuning outputs/dota15_sp_ft_rep3/best_stg2.pth \
  --output-dir outputs/head_only_rep3 \
  --epoches 20 \
  --lr 1e-4 \
  > outputs/head_only_rep3/train.log 2>&1 &
echo $! > outputs/head_only_rep3/train.pid
echo "PID: $(cat outputs/head_only_rep3/train.pid)"
sleep 3
echo "=== process alive? ==="
ps -p "$(cat outputs/head_only_rep3/train.pid)" -o pid,etime,cmd --no-headers | cut -c1-140 || echo "NOT ALIVE"
echo "=== log head ==="
head -20 outputs/head_only_rep3/train.log
