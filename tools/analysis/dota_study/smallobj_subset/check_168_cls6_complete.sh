#!/bin/bash
sshpass -p 'cx123456' ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  -o ConnectTimeout=15 cx@192.168.1.168 '
echo "=== HOST / TIME ==="; hostname; date
echo "=== TRAIN PROC ==="; ps aux | grep "tools/train/train.py" | grep -v grep | head -4 || echo NO_PROC
echo "=== TMUX 0 tail ==="; tmux capture-pane -p -t 0 -S -25 2>&1 | tail -25
echo "=== OUTPUT DIR ==="; ls -lh ~/cx_dir/projects/model_research/deimv2_daod/outputs/dota15_cls6/ 2>/dev/null | head -15
echo "=== CONFIG ==="; grep -E "output_dir|epoches|total_batch_size|img_folder" ~/cx_dir/projects/model_research/deimv2_daod/configs/custom_obb/dota15/sp_ft_rep3_cls6_168.yml | head -8
echo "=== DISK ==="; df -h /data | tail -1
'
