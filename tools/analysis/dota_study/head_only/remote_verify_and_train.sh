#!/bin/bash
cd /home/cx/cx_dir/projects/deimv2_daod || exit 1
echo "=== HEAD ==="
git log -1 --format='%h %ci %s'
echo "=== status ==="
git status --porcelain=v1 -uall
echo "=== head_only scripts ==="
ls -l tools/analysis/dota_study/head_only/
echo "=== verify_freeze ==="
source /home/cx/miniconda3/etc/profile.d/conda.sh
conda activate deimv2
python tools/analysis/dota_study/head_only/verify_freeze.py 2>&1 | tail -8
