#!/bin/bash
sshpass -p 'cx123456' ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  -o ConnectTimeout=15 cx@192.168.1.168 '
D=/data/cx_dir/project_data/model_test/small_cls6
echo "=== sizes ==="; du -sh $D $D/train_1024 $D/val_1024 2>&1
echo "=== file counts ==="
for s in train_1024 val_1024; do printf "%s images=" $s; find $D/$s/images -maxdepth 1 -type f | wc -l; printf "%s labels=" $s; find $D/$s/labelTxt -maxdepth 1 -type f | wc -l; done
echo "=== top-level ==="; ls -la $D | head -20
echo "=== meta head ==="; head -c 1800 $D/subset_meta.json 2>&1; echo
echo "=== sample image types ==="; find $D/train_1024/images -maxdepth 1 -type f | head -2 | sed "s#^#$D/#"
echo "=== original dataset roots? ==="; ls -d /data/cx_dir/project_data/model_test/DOTA* /data/cx_dir/project_data/model_test/*V1.5* /data/cx_dir/project_data/model_test/small32* 2>/dev/null | head
'
