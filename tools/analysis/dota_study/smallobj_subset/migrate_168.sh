#!/bin/bash
set -euo pipefail
SRC=/mnt/disk8t/cx_dir/data/datasets/DOTA-V1.5/small_cls6
DST=/data/cx_dir/project_data/model_test/small_cls6
echo "=== start $(date) ==="
echo "source: $SRC"
echo "target: 168:$DST"

# Compress on 165, stream over SSH, decompress into the target path on 168.
# Only creates/uses $DST on the remote; never touches other remote files.
sshpass -p 'cx123456' ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  -o ConnectTimeout=15 cx@192.168.1.168 "mkdir -p '$DST' && tar -xzf - -C '$DST'" \
  < <(tar -czf - -C "$(dirname "$SRC")" "$(basename "$SRC")") \
  || { echo "TRANSFER_FAILED"; exit 1; }

echo "=== transferred $(date) ==="
sshpass -p 'cx123456' ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  -o ConnectTimeout=15 cx@192.168.1.168 "echo '=== target after ==='; ls -ld '$DST' '$DST/small_cls6' 2>&1; echo -n 'train images: '; ls '$DST/small_cls6/train_1024/images' 2>/dev/null | wc -l; echo -n 'val images: '; ls '$DST/small_cls6/val_1024/images' 2>/dev/null | wc -l; du -sh '$DST/small_cls6' 2>/dev/null"
echo "=== done $(date) ==="
