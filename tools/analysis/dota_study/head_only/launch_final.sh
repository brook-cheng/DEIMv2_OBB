#!/bin/bash
set -e
cd /mnt/disk8t/cx_dir/projects/deimv2_daod || exit 1
source /home/cx/miniconda3/etc/profile.d/conda.sh
conda activate deimv2
OUT=outputs/head_only_final
mkdir -p "$OUT"
echo "=== launch FINAL head-only training (A+B+C) on GPU 1 ==="
echo "time: $(date)"
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=/mnt/disk8t/cx_dir/projects/deimv2_daod \
DSH_REPO_ROOT=/mnt/disk8t/cx_dir/projects/deimv2_daod \
  nohup python /tmp/head_only_final.py \
  --tuning outputs/dota15_sp_ft_rep3/best_stg2.pth \
  --output-dir "$OUT" \
  --epoches 10 --lr 1e-4 --bs 8 --workers 8 --val-every 5 \
  > "$OUT/train.log" 2>&1 &
echo $! > "$OUT/train.pid"
echo "PID: $(cat "$OUT/train.pid")"
sleep 8
echo "=== process ==="
ps -p "$(cat "$OUT/train.pid")" -o pid,etime,cmd --no-headers | cut -c1-110 || echo "NOT ALIVE"
echo "=== key lines ==="
grep -E 'head-only|trainable parameters|building train_dataloader' "$OUT/train.log" | head -10
echo "=== GPU1 ==="
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader | tail -1
