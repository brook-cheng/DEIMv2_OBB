#!/bin/bash
cd /mnt/disk8t/cx_dir/projects/deimv2_daod
echo "=== process ==="
ps -p 3541513 -o pid,etime --no-headers || echo "DEAD"
echo "=== log size / mtime ==="
ls -l --time-style=+%H:%M:%S outputs/head_only_rep3/train.log | awk '{print $5, $6}'
echo "=== latest epoch marker ==="
grep -o 'Epoch [0-9]*:' outputs/head_only_rep3/train.log | tail -1
echo "=== it/s sample ==="
grep -o '[0-9]*/7874' outputs/head_only_rep3/train.log | tail -1
echo "=== last loss line ==="
grep -o 'total=[0-9.]*' outputs/head_only_rep3/train.log | tail -1
echo "=== GPU1 ==="
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader | tail -1
