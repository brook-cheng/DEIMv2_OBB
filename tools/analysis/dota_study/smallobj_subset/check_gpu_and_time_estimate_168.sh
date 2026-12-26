#!/bin/bash
sshpass -p 'cx123456' ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  -o ConnectTimeout=15 cx@192.168.1.168 '
REPO=/home/cx/cx_dir/projects/model_research/deimv2_daod
echo "=== TIME ==="; date
echo "=== GPU ==="; nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader
echo "=== GPU apps ==="; nvidia-smi --query-compute-apps=gpu_uuid,pid,used_gpu_memory --format=csv,noheader | head -12
echo "=== tmux ==="
for s in d1_sch1 d1_sch2 d2_tinyformer d2_redhf d3_qrefiner; do
  tmux list-panes -t $s -F "$s dead=#{pane_dead} exit=#{pane_dead_status}" 2>/dev/null | head -1
done
echo "=== progress/times ==="
for d in dota15_cls6_s_fz dota15_cls6_s_fz_d1_sch1 dota15_cls6_s_fz_d1_sch2 dota15_cls6_s_fz_d2_tinyformer dota15_cls6_s_fz_d2_redhf dota15_cls6_s_fz_d3_qrefiner; do
  echo "-- $d"
  ls -ld --time-style="+%m-%d %H:%M" $REPO/outputs/$d 2>/dev/null | awk "{print \$6, \$7}"
  ls -l --time-style="+%m-%d %H:%M" $REPO/outputs/$d/train.log 2>/dev/null | awk "{print \$6, \$7}"
  tr "\r" "\n" < $REPO/outputs/$d/train.log 2>/dev/null | grep -aE "^Epoch [0-9]+:" | tail -1 | cut -c1-130
  grep -aE "exit reason|Training time" $REPO/outputs/$d/train.log 2>/dev/null | tail -2
done
echo "=== d2_redhf / d3 progress from log.txt ==="
tail -1 $REPO/outputs/dota15_cls6_s_fz_d2_redhf/log.txt 2>/dev/null | python3 -c "import sys,json; d=json.loads(sys.stdin.read()); print(\"redhf epoch\",d.get(\"epoch\"),\"seen\",d.get(\"test_seen\"))" 2>/dev/null || true
tail -1 $REPO/outputs/dota15_cls6_s_fz_d3_qrefiner/log.txt 2>/dev/null | python3 -c "import sys,json; d=json.loads(sys.stdin.read()); print(\"qrefiner epoch\",d.get(\"epoch\"),\"seen\",d.get(\"test_seen\"))" 2>/dev/null || true
echo "=== d2_redhf train proc start time ==="
ps -eo pid,lstart,etime,cmd | grep "tools/train/train.py" | grep -v grep | grep -E "redhf|qrefiner" | cut -c1-180
'
