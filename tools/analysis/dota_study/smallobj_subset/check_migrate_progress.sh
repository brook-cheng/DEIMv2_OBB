#!/bin/bash
echo "=== 168 target ==="
sshpass -p 'cx123456' ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  -o ConnectTimeout=15 cx@192.168.1.168 '
D=/data/cx_dir/project_data/model_test/small_cls6
echo "du:"; du -sh "$D" 2>/dev/null
echo "files:"; find "$D" -type f 2>/dev/null | wc -l
echo "dirs:"; find "$D" -maxdepth 2 -type d 2>/dev/null | head -10
echo "sample:"; ls "$D" 2>/dev/null | head -5
'
echo "=== 165 processes ==="
ps aux | grep -E 'migrate_168|tar -czf|sshpass.*168' | grep -v grep | head -5
