#!/bin/bash
# Read-only connectivity + target path check on 192.168.1.168 via password auth
sshpass -p 'cx123456' ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  -o ConnectTimeout=15 cx@192.168.1.168 'echo CONNECT_OK; echo "=== whoami ==="; whoami; echo "=== hostname ==="; hostname; echo "=== target path ==="; ls -ld /data/cx_dir/project_data/model_test 2>&1 || echo TARGET_MISSING; echo "=== parent ==="; ls -ld /data/cx_dir/project_data 2>&1 || echo PARENT_MISSING; echo "=== disk ==="; df -h /data 2>&1 | tail -2; echo "=== tar/rsync ==="; command -v tar; command -v rsync || echo NO_RSYNC'
