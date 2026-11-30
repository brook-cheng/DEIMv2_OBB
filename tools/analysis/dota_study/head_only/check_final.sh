#!/bin/bash
cd /mnt/disk8t/cx_dir/projects/deimv2_daod
echo "=== process ==="
ps -p 3598028 -o pid,etime --no-headers || echo DEAD
echo "=== key lines ==="
grep -E 'head-only|trainable parameters|building train_dataloader|val-throttle' outputs/head_only_final/train.log | head -12
echo "=== progress ==="
grep -o 'Epoch [0-9]*:' outputs/head_only_final/train.log | tail -1
grep -o '[0-9]*/1968' outputs/head_only_final/train.log | tail -1
echo "=== GPU1 ==="
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader | tail -1
