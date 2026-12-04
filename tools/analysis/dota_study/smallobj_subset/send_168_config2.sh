#!/bin/bash
# This script's stdin is the config content; forward it to 168 target path.
sshpass -p 'cx123456' ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  -o ConnectTimeout=15 cx@192.168.1.168 \
  'cat > /data/cx_dir/project_data/model_test/small_cls6/sp_ft_rep3_cls6_168.yml && echo WROTE'
