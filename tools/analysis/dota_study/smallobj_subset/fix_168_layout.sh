#!/bin/bash
set -e
BASE=/data/cx_dir/project_data/model_test/small_cls6
echo "=== before ==="
ls -la "$BASE" | head -6
# Flatten one nested level, entirely inside the target path:
#   model_test/small_cls6/small_cls6/{train_1024,val_1024,subset_meta.json}
# -> model_test/small_cls6/{train_1024,val_1024,subset_meta.json}
if [ -d "$BASE/small_cls6" ]; then
  shopt -s dotglob
  mv "$BASE"/small_cls6/* "$BASE"/
  rmdir "$BASE/small_cls6"
fi
echo "=== after ==="
ls -la "$BASE" | head -10
echo "=== counts ==="
echo -n "train images: "; ls "$BASE/train_1024/images" | wc -l
echo -n "train labels: "; ls "$BASE/train_1024/labelTxt" | wc -l
echo -n "val images: "; ls "$BASE/val_1024/images" | wc -l
echo -n "val labels: "; ls "$BASE/val_1024/labelTxt" | wc -l
echo "=== size ==="
du -sh "$BASE"
echo "=== meta ==="
head -12 "$BASE/subset_meta.json"
echo "=== other target dirs untouched ==="
ls -ld /data/cx_dir/project_data/model_test/deimv2_obb_train_data /data/cx_dir/project_data/model_test/synthetic_ellipse
