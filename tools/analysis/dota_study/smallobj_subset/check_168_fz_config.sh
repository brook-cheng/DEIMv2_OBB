#!/bin/bash
sshpass -p 'cx123456' ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  -o ConnectTimeout=15 cx@192.168.1.168 '
echo "=== HOST / TIME ==="; hostname; date
echo "=== fz config exists ==="
F=/home/cx/cx_dir/projects/model_research/deimv2_daod/configs/custom_obb/dota15/sp_fz_rep3_cls6_168.yml
ls -l "$F" 2>&1
echo "=== key lines ==="
grep -n "finetune\|epoches\|flat_epoch\|no_aug_epoch\|total_batch_size\|stop_epoch\|checkpoint_freq\|img_folder\|ann_folder\|output_dir\|num_classes\|name: dinov3\|weights_path" "$F" 2>&1 | head -40
echo "=== diff vs ft config ==="
diff -u /home/cx/cx_dir/projects/model_research/deimv2_daod/configs/custom_obb/dota15/sp_ft_rep3_cls6_168.yml "$F" 2>&1 | head -80
echo "=== git status ==="
cd /home/cx/cx_dir/projects/model_research/deimv2_daod && git status --porcelain -uall | head -12
'
