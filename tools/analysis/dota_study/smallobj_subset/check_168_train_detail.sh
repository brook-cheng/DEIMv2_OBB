#!/bin/bash
sshpass -p 'cx123456' ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  -o ConnectTimeout=15 cx@192.168.1.168 '
echo "=== train process env (PID 2419296) ==="
tr "\0" "\n" < /proc/2419296/environ 2>/dev/null | grep -E "CUDA_VISIBLE|DSH_REPO|PYTHONPATH|CONDA" | head -10
echo "=== config diff (working tree vs HEAD) ==="
cd ~/cx_dir/projects/model_research/deimv2_daod && git diff -- configs/custom_obb/dota15/sp_ft_rep3_cls6_168.yml | head -60
echo "=== config key lines ==="
grep -E "epoches|total_batch_size|output_dir|tuning|resume|img_folder|ann_folder" ~/cx_dir/projects/model_research/deimv2_daod/configs/custom_obb/dota15/sp_ft_rep3_cls6_168.yml | head -15
echo "=== output dir contents ==="
ls -lh ~/cx_dir/projects/model_research/deimv2_daod/outputs/dota15_cls6/ 2>/dev/null | head -12
echo "=== tmux 0 pane pid ==="
tmux list-panes -t 0 -F "#{pane_pid} #{pane_tty}" 2>/dev/null
'
