#!/bin/bash
cd /mnt/disk8t/cx_dir/projects/deimv2_daod
echo "=== checkpoints ==="
ls -lh outputs/head_only_final/*.pth 2>/dev/null || echo "NO CHECKPOINTS"
echo "=== last 40 lines ==="
tail -40 outputs/head_only_final/train.log | cut -c1-140
echo "=== best_stat mentions ==="
grep -i 'best_stat\|best epoch\|restored\|restore' outputs/head_only_final/train.log | tail -10 | cut -c1-140
