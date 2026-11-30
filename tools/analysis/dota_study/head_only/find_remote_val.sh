#!/bin/bash
echo "=== actual val images ==="
ls -ld /mnt/disk8t/cx_dir/data/datasets/DOTA-V1.5/split/val_1024/images
echo "=== actual val labels ==="
ls -ld /mnt/disk8t/cx_dir/data/datasets/DOTA-V1.5/split/val_1024/labelTxt
echo "=== count ==="
ls /mnt/disk8t/cx_dir/data/datasets/DOTA-V1.5/split/val_1024/images | wc -l
