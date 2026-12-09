#!/bin/bash
sshpass -p 'cx123456' ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  -o ConnectTimeout=15 cx@192.168.1.168 '
F=/home/cx/cx_dir/projects/model_research/deimv2_daod/configs/custom_obb/dota15/sp_ft_rep3_cls6_168.yml
echo "=== lines 78-100 ==="
nl -ba "$F" | sed -n "78,100p"
echo "=== all stop_epoch / epoches / no_aug ==="
grep -n "stop_epoch\|epoches\|no_aug_epoch\|checkpoint_freq\|flat_epoch" "$F"
echo "=== all output pth files ==="
ls -lh /home/cx/cx_dir/projects/model_research/deimv2_daod/outputs/dota15_cls6/*.pth 2>/dev/null
echo "=== best_stg2 save condition in code ==="
grep -n "best_stg2\|stop_epoch" /home/cx/cx_dir/projects/model_research/deimv2_daod/engine/solver/det_solver.py | head -20
'
