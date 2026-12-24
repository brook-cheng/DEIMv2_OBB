#!/bin/bash
sshpass -p 'cx123456' ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  -o ConnectTimeout=15 cx@192.168.1.168 '
cd /home/cx/cx_dir/projects/model_research/deimv2_daod || exit 1
echo "=== git ==="; git log -2 --oneline; git status --porcelain -uall | head -5
echo "=== files ==="; ls -l engine/deim/resampler_net.py configs/custom_obb/dota15/s_fz_rep3_cls6_168_d1_sch2.yml test/contracts/test_direction1_input_deformer.py 2>&1
echo "=== pytest available? ==="
source /home/cx/miniconda3/etc/profile.d/conda.sh; conda activate deimv2
python -m pytest --version 2>&1 | head -2
echo "=== run scheme2 + scheme1 tests (CPU) ==="
python -m pytest test/contracts/test_direction1_input_deformer.py test/contracts/test_direction1_input_resampler.py -q 2>&1 | tail -15
'
