#!/bin/bash
sshpass -p 'cx123456' ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  -o ConnectTimeout=15 cx@192.168.1.168 'echo "=== target contents ==="; ls -la /data/cx_dir/project_data/model_test | head -30'
