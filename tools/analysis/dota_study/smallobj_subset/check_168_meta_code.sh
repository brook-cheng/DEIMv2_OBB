#!/bin/bash
sshpass -p 'cx123456' ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  -o ConnectTimeout=15 cx@192.168.1.168 '
cd /home/cx/cx_dir/projects/model_research/deimv2_daod
echo "=== HEAD ==="; git log -1 --oneline
echo "=== meta write in _solver.py ==="; grep -n "meta\|obb_angle_contract" engine/solver/_solver.py | head -15 || echo NO_META_CODE
echo "=== state_dict def ==="; grep -n "def state_dict" engine/solver/_solver.py | head -5
echo "=== commit 2d13193 present? ==="; git cat-file -t 2d13193 2>&1 || echo COMMIT_ABSENT
echo "=== is HEAD ancestor of 2d13193? ==="; git merge-base --is-ancestor HEAD 2d13193 2>/dev/null && echo YES_OLD || echo NO_NEW
'
