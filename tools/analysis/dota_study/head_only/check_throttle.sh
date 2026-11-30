#!/bin/bash
cd /mnt/disk8t/cx_dir/projects/deimv2_daod
echo "=== val-throttle calls so far ==="
grep 'val-throttle' outputs/head_only_final/train.log | tail -10
echo "=== validation summary count ==="
grep -c 'Validation Summary' outputs/head_only_final/train.log
echo "=== speed (last 5) ==="
grep -oE '[0-9]+\.[0-9]+it/s' outputs/head_only_final/train.log | tail -5
