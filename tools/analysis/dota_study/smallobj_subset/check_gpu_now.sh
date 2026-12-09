#!/bin/bash
sshpass -p 'cx123456' ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  -o ConnectTimeout=15 cx@192.168.1.168 '
echo "=== GPU now ==="
nvidia-smi --query-gpu=index,name,uuid,memory.used,memory.total,utilization.gpu --format=csv 2>&1 | head -7
echo "=== compute procs ==="
nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory --format=csv 2>&1 | head -12
echo "=== process 3784130 ==="
ps -p 3784130 -o pid,user,etime,cmd --no-headers 2>/dev/null | cut -c1-160 || echo PID_GONE
'
