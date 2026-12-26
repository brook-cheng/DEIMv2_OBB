#!/bin/bash
sshpass -p 'cx123456' scp -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  -o ConnectTimeout=15 /tmp/eval_ablation_gpu0.sh cx@192.168.1.168:/tmp/eval_ablation_gpu0.sh
sshpass -p 'cx123456' scp -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  -o ConnectTimeout=15 /tmp/eval_ablation_gpu1.sh cx@192.168.1.168:/tmp/eval_ablation_gpu1.sh
sshpass -p 'cx123456' ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  -o ConnectTimeout=15 cx@192.168.1.168 '
rm -f /tmp/eval_ablation_gpu0.log /tmp/eval_ablation_gpu1.log
nohup bash /tmp/eval_ablation_gpu0.sh > /tmp/eval_ablation_gpu0.log 2>&1 &
echo "GPU0_PID=$!"
nohup bash /tmp/eval_ablation_gpu1.sh > /tmp/eval_ablation_gpu1.log 2>&1 &
echo "GPU1_PID=$!"
sleep 3
ps -eo pid,etime,cmd | grep eval_checkpoint_ap.py | grep -v grep | cut -c1-180
'
