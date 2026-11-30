#!/bin/bash
cd /mnt/disk8t/cx_dir/projects/deimv2_daod
echo "=== process ==="
ps -p 3568629 -o pid,etime --no-headers || echo "DEAD"
echo "=== log size ==="
ls -l --time-style=+%H:%M:%S outputs/head_only_bs8/train.log | awk '{print $5, $6}'
echo "=== epoch / iter ==="
grep -o 'Epoch [0-9]*:' outputs/head_only_bs8/train.log | tail -1
grep -o '[0-9]*/1968' outputs/head_only_bs8/train.log | tail -1
echo "=== speed samples (last 5 it/s readings) ==="
grep -oE '[0-9]+\.[0-9]+it/s' outputs/head_only_bs8/train.log | tail -5
echo "=== validation lines ==="
grep -iE 'val|mAP|AP50|evaluate' outputs/head_only_bs8/train.log | tail -8 | cut -c1-140
echo "=== GPU1 ==="
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader | tail -1
