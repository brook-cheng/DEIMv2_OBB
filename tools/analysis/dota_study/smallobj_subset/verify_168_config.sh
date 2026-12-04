#!/bin/bash
sshpass -p 'cx123456' ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  -o ConnectTimeout=15 cx@192.168.1.168 '
F=/data/cx_dir/project_data/model_test/small_cls6/sp_ft_rep3_cls6_168.yml
echo "=== config on 168 ==="
ls -l "$F"
grep -E "img_folder|ann_folder|num_classes|epoches|168" "$F" | head -12
'
