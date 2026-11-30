#!/bin/bash
cd /mnt/disk8t/cx_dir/projects/deimv2_daod
echo "=== process ==="
ps -p 3598028 -o pid,etime,cmd --no-headers | cut -c1-120 || echo FINISHED
echo "=== epoch9 progress ==="
grep -o 'Epoch 9:.*' outputs/head_only_final/train.log | tail -1 | cut -c1-150
grep -o '[0-9]*/1968' outputs/head_only_final/train.log | tail -1
echo "=== log mtime ==="
ls -l --time-style=+%H:%M:%S outputs/head_only_final/train.log | awk '{print $5,$6}'
echo "=== tail ==="
tail -5 outputs/head_only_final/train.log | cut -c1-160
