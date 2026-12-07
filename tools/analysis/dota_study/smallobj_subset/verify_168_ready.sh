#!/bin/bash
sshpass -p 'cx123456' ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  -o ConnectTimeout=15 cx@192.168.1.168 '
D=/data/cx_dir/project_data/model_test/small_cls6
echo "=== CONNECT_OK $(hostname) $(date) ==="
echo "=== top-level ==="
ls -la "$D" | head -12
echo "=== counts ==="
for s in train_1024 val_1024; do
  echo -n "$s images: "; ls "$D/$s/images" 2>/dev/null | wc -l
  echo -n "$s labels: "; ls "$D/$s/labelTxt" 2>/dev/null | wc -l
done
echo "=== size ==="
du -sh "$D" 2>/dev/null
echo "=== meta ==="
head -14 "$D/subset_meta.json" 2>/dev/null
echo "=== sample label classes (train first file) ==="
F=$(ls "$D/train_1024/labelTxt" 2>/dev/null | head -1)
echo "file: $F"
awk "{print \$9}" "$D/train_1024/labelTxt/$F" 2>/dev/null | sort | uniq -c | sort -rn | head -10
echo "=== config ==="
ls -l "$D/sp_ft_rep3_cls6_168.yml" 2>/dev/null
'
