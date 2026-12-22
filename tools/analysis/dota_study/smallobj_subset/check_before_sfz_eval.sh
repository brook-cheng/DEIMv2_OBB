#!/bin/bash
sshpass -p 'cx123456' ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  -o ConnectTimeout=15 cx@192.168.1.168 '
echo "=== HOST / TIME ==="; hostname; date
REPO=/home/cx/cx_dir/projects/model_research/deimv2_daod
echo "=== eval workspace ==="
ls -l /tmp/smallobj_eval/ 2>&1 | head -6
echo "=== existing AP JSONs ==="
ls -l "$REPO/out/dota_study/q_supplement/" 2>&1 | grep -E "ap_cls6_.*sixbins" | head -8
echo "=== s_fz outputs ==="
ls -l "$REPO/outputs/dota15_cls6_s_fz/"*.pth 2>&1 | head -12
echo "=== repo git ==="
cd "$REPO" && git log -2 --oneline && git status --porcelain -uall | head -8
echo "=== GPU ==="
nvidia-smi --query-gpu=index,name,uuid,memory.used,memory.total,utilization.gpu --format=csv 2>&1 | head -7
echo "=== GPU procs ==="
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_gpu_memory --format=csv,noheader 2>&1 | head -8
echo "=== config exists ==="
ls -l "$REPO/configs/custom_obb/dota15/s_fz_rep3_cls6_168.yml" 2>&1
'
