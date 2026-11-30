#!/bin/bash
cd /mnt/disk8t/cx_dir/projects/deimv2_daod
echo "=== process ==="
ps -p 3598028 -o pid,etime --no-headers || echo "FINISHED"
echo "=== last epoch markers ==="
grep -o 'Epoch [0-9]*:' outputs/head_only_final/train.log | tail -3
echo "=== val-throttle calls ==="
grep 'val-throttle' outputs/head_only_final/train.log | tail -6
echo "=== final summary ==="
grep -A8 -E 'Training Summary|Validation Summary' outputs/head_only_final/train.log | tail -25 | cut -c1-120
echo "=== checkpoints ==="
ls -lh outputs/head_only_final/*.pth 2>/dev/null | head -10
echo "=== GPU1 ==="
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tail -1
