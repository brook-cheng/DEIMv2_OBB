#!/bin/bash
cd /mnt/disk8t/cx_dir/projects/deimv2_daod
echo "=== before ==="
ps -p 3568629 -o pid,etime --no-headers || echo "already dead"
kill 3568629 2>/dev/null && echo "kill sent" || echo "kill failed"
sleep 8
ps -p 3568629 -o pid,etime --no-headers || echo "process gone"
echo "=== GPU1 ==="
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tail -1
echo "=== last progress ==="
grep -o 'Epoch [0-9]*:' outputs/head_only_bs8/train.log | tail -1
grep -o '[0-9]*/1968' outputs/head_only_bs8/train.log | tail -1
