#!/bin/bash
sshpass -p 'cx123456' ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  -o ConnectTimeout=15 cx@192.168.1.168 '
echo "=== TIME ==="; date
echo "=== samples (GPU util%) ==="
for i in $(seq 1 15); do nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader,nounits | tr "\n" " | "; echo; sleep 1; done
echo "=== cpu load ==="; uptime; nproc
echo "=== top cpu procs ==="; ps -eo pid,user,pcpu,pmem,comm --sort=-pcpu | head -10
'
