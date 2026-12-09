#!/bin/bash
sshpass -p 'cx123456' ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  -o ConnectTimeout=15 cx@192.168.1.168 '
echo "=== candidate checkpoints on 168 ==="
for p in \
  ~/cx_dir/projects/model_research/deimv2_daod/outputs/dota15_sp_ft_rep3/best_stg2.pth \
  ~/cx_dir/projects/model_research/deimv2_daod/outputs/dota15_sp_ft_rep3/best_stg1.pth \
  ~/cx_dir/projects/model_research/deimv2_daod/outputs/dota15_sp_ft_rep3/last.pth \
  ~/cx_dir/projects/model_research/deimv2_daod/outputs/dota15_cls6/last.pth \
  ~/cx_dir/projects/model_research/deimv2_daod/outputs/dota15_cls6/best_stg1.pth; do
  if [ -f "$p" ]; then echo "EXISTS $(ls -lh "$p" | awk "{print \$5}") $p"; else echo "MISSING $p"; fi
done
echo "=== all outputs dirs ==="
find ~/cx_dir/projects/model_research/deimv2_daod/outputs -maxdepth 2 -name "*.pth" 2>/dev/null | head -25
echo "=== GPU now ==="
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv 2>&1 | head -7
'
