#!/bin/bash
cd /mnt/disk8t/cx_dir/projects/deimv2_daod
LOG=outputs/head_only_bs8/train.log
echo "=== epoch markers with timestamps ==="
grep -nE 'Epoch [0-9]+|Validation Summary|mAP50|test_AP50|time:|Total|epoch time' "$LOG" | tail -30 | cut -c1-160
echo "=== full speed distribution ==="
grep -oE '[0-9]+\.[0-9]+it/s' "$LOG" | sort -n | awk '{a[NR]=$1} END {if(NR>0){print "n="NR" min="a[1]" median="a[int(NR/2)]" max="a[NR]}}'
echo "=== checkpoint saves ==="
grep -iE 'saving|checkpoint|best' "$LOG" | tail -10 | cut -c1-140
