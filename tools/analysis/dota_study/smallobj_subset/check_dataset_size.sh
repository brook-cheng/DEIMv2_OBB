#!/bin/bash
R=/mnt/disk8t/cx_dir/data/datasets/DOTA-V1.5/small_cls6
echo "=== physical usage (hardlinked once) ==="
du -sh "$R"
echo "=== by split ==="
du -sh "$R/train_1024" "$R/val_1024"
echo "=== by content ==="
du -sh "$R/train_1024/images" "$R/train_1024/labelTxt" "$R/val_1024/images" "$R/val_1024/labelTxt"
echo "=== file counts ==="
for d in train_1024 val_1024; do
  echo -n "$d images: "; ls "$R/$d/images" | wc -l
  echo -n "$d labels: "; ls "$R/$d/labelTxt" | wc -l
done
echo "=== logical/apparent size (space needed for a copy) ==="
du -sh --apparent-size "$R"
du -sh --apparent-size "$R/train_1024/images" "$R/val_1024/images"
echo "=== filesystem free ==="
df -h /mnt/disk8t | tail -1
