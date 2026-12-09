#!/bin/bash
sshpass -p 'cx123456' ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  -o ConnectTimeout=15 cx@192.168.1.168 '
echo "=== HOST / TIME ==="; hostname; date
echo "=== full-class model dir ==="
D=/data/cx_dir/projects/model_research/deimv2_daod/outputs/dota15_sp_ft_rep3
ls -lh "$D" 2>&1 | head -15
echo "=== candidate ckpt ==="
for f in best_stg2.pth best_stg1.pth last.pth; do
  p="$D/$f"
  if [ -f "$p" ]; then echo "EXISTS $(stat -c "%s bytes, mtime %y" "$p") $p"; else echo "MISSING $p"; fi
done
echo "=== sha256 (best_stg2) ==="
sha256sum "$D/best_stg2.pth" 2>/dev/null || echo NO_SHA
echo "=== GPU now ==="
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv 2>&1 | head -7
echo "=== GPU compute procs ==="
nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory --format=csv 2>&1 | head -10
'
