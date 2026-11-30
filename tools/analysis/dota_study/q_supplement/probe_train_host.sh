#!/bin/bash
# Read-only hardware / access probe for the training host. Run inside WSL.
echo "=== HOSTNAME ==="
hostname
echo
echo "=== GPU (nvidia-smi) ==="
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu --format=csv
else
    echo "nvidia-smi NOT FOUND"
fi
echo
echo "=== DISK ==="
df -h / /mnt/d /mnt/disk8t /home/cx 2>/dev/null || true
echo
echo "=== MEMORY ==="
free -h
echo
echo "=== CPU ==="
nproc
echo
echo "=== TRAINING DATA PATHS ==="
for p in /mnt/disk8t/cx_dir/data/datasets/DOTA-V1.5/split/train_1024/images \
         /mnt/disk8t/cx_dir/data/datasets/DOTA-V1.5/split/train_1024/labelTxt \
         /home/cx/cx_dir/projects/deimv2_daod \
         /home/cx/apps/miniconda3/envs/deimv2; do
    if [ -e "$p" ]; then echo "EXISTS  $p"; else echo "MISSING $p"; fi
done
echo
echo "=== SSH CONFIG ==="
if [ -f ~/.ssh/config ]; then cat ~/.ssh/config; else echo "(no ~/.ssh/config)"; fi
echo
echo "=== KNOWN HOST ENTRIES ==="
if [ -f ~/.ssh/known_hosts ]; then awk '{print $1}' ~/.ssh/known_hosts | sort -u | head -30; else echo "(no known_hosts)"; fi
echo
echo "=== MOUNT TABLE (relevant) ==="
mount | grep -E 'disk8t|/home/cx' || echo "(none)"
