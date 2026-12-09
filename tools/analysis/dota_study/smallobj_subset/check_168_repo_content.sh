#!/bin/bash
sshpass -p 'cx123456' ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  -o ConnectTimeout=15 cx@192.168.1.168 '
cd /home/cx/cx_dir/projects/model_research/deimv2_daod
echo "=== repo head ==="; git log -1 --oneline 2>&1
echo "=== configs/custom_obb/dota15 ==="; ls configs/custom_obb/dota15/ 2>&1 | head -20
echo "=== analysis dirs ==="; ls tools/analysis/dota_study/ 2>&1 | head -20
echo "=== engine eval ==="; ls engine/eval/ 2>&1 | head -10
echo "=== python env ==="; which python; python -c "import torch; print(torch.__version__)" 2>&1 | head -3
'
