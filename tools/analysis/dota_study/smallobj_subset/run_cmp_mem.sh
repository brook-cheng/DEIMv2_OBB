#!/bin/bash
source /home/cx/apps/miniconda3/etc/profile.d/conda.sh
conda activate deimv2
cd /mnt/d/cx/thired/deimv2_daod
python tools/analysis/dota_study/smallobj_subset/compare_freeze_scope_memory.py 2>&1 | grep -E 'freeze_all|OOM'
