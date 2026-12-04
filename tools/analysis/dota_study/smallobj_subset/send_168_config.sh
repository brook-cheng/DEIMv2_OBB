#!/bin/bash
# Receive config on 165 via stdin into a temp file, then send to 168 target path
cat > /tmp/cls6_168.yml
sshpass -p 'cx123456' ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  -o ConnectTimeout=15 cx@192.168.1.168 \
  "cat > /data/cx_dir/project_data/model_test/small_cls6/sp_ft_rep3_cls6_168.yml && echo WROTE_168" \
  < /tmp/cls6_168.yml
