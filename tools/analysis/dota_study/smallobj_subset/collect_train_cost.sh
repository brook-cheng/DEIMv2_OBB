#!/bin/bash
sshpass -p 'cx123456' ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  -o ConnectTimeout=15 cx@192.168.1.168 '
REPO=/home/cx/cx_dir/projects/model_research/deimv2_daod
for name in dota15_cls6 dota15_cls6_sp_fz; do
  D=$REPO/outputs/$name
  echo "================ $name ================"
  echo "=== train.log tail ==="
  tail -6 "$D/train.log" 2>/dev/null | cut -c1-140
  echo "=== timing lines ==="
  grep -iE "Training time|exit reason" "$D/train.log" 2>/dev/null | tail -5
  echo "=== checkpoint mtimes ==="
  ls -l --time-style="+%Y-%m-%d %H:%M:%S" "$D"/*.pth 2>/dev/null | awk "{print \$6, \$7, \$8}" | head -12
  echo "=== summary event files ==="
  ls -l --time-style="+%Y-%m-%d %H:%M:%S" "$D/summary" 2>/dev/null | awk "{print \$5, \$6, \$7, \$8}" | head -8
done
'
