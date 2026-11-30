#!/bin/bash
cd /mnt/disk8t/cx_dir/projects/deimv2_daod
echo "=== before ==="
ps -p 3541513 -o pid,etime --no-headers || echo "already dead"
kill 3541513 2>/dev/null && echo "kill signal sent" || echo "kill failed"
sleep 8
echo "=== after ==="
ps -p 3541513 -o pid,etime --no-headers || echo "process gone"
echo "=== GPU1 now ==="
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader | tail -1
echo "=== note ==="
echo "At stop: $(grep -o 'Epoch [0-9]*:' outputs/head_only_rep3/train.log | tail -1) $(grep -o '[0-9]*/7874' outputs/head_only_rep3/train.log | tail -1)"
