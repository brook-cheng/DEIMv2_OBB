#!/bin/bash
set -e
cd /mnt/disk8t/cx_dir/projects/deimv2_daod
source /home/cx/miniconda3/etc/profile.d/conda.sh
conda activate deimv2
mkdir -p outputs/head_only_rep3
echo "=== launch head-only training (latest script in /tmp) on GPU 1 ==="
echo "time: $(date)"
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=/mnt/disk8t/cx_dir/projects/deimv2_daod \
DSH_REPO_ROOT=/mnt/disk8t/cx_dir/projects/deimv2_daod \
  nohup python /tmp/head_only_latest.py \
  --tuning outputs/dota15_sp_ft_rep3/best_stg2.pth \
  --output-dir outputs/head_only_rep3 \
  --epoches 20 \
  --lr 1e-4 \
  > outputs/head_only_rep3/train.log 2>&1 &
echo $! > outputs/head_only_rep3/train.pid
echo "PID: $(cat outputs/head_only_rep3/train.pid)"
sleep 6
echo "=== process ==="
ps -p "$(cat outputs/head_only_rep3/train.pid)" -o pid,etime,cmd --no-headers | cut -c1-130 || echo "NOT ALIVE"
echo "=== log head ==="
head -15 outputs/head_only_rep3/train.log
