#!/bin/bash
sshpass -p 'cx123456' ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  -o ConnectTimeout=15 cx@192.168.1.168 '
D=/data/cx_dir/project_data/model_test/small_cls6
echo "=== sample train images ==="; find $D/train_1024/images -maxdepth 1 -type f | sort | head -8
echo "=== sample train labels ==="; find $D/train_1024/labelTxt -maxdepth 1 -type f | sort | head -8
echo "=== sample val images ==="; find $D/val_1024/images -maxdepth 1 -type f | sort | head -5
echo "=== any nonstandard names? ==="; find $D/train_1024/images -maxdepth 1 -type f | sed "s#.*/##" | grep -vE "^[A-Za-z0-9_]+__[0-9]+__[0-9]+___[0-9]+\.[A-Za-z]+$" | head -5
echo "=== label sample head ==="; L=$(find $D/train_1024/labelTxt -maxdepth 1 -type f | sort | head -1); echo $L; head -3 $L
echo "=== label dimensions? image size ==="; IMG=$(find $D/train_1024/images -maxdepth 1 -type f | sort | head -1); file $IMG; python3 -c "from PIL import Image; im=Image.open(\"$IMG\"); print(im.size)" 2>/dev/null || true
echo "=== label identifier strings? ==="; grep -R "image source" $D/subset_meta.json | head -2
'
