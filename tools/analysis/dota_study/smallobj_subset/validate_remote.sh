#!/bin/bash
source /home/cx/miniconda3/etc/profile.d/conda.sh
conda activate deimv2
cd /mnt/disk8t/cx_dir/projects/deimv2_daod
python /tmp/validate_loader.py 2>&1 | grep -E 'dataloader:|n=|tensor shape|OK|Error|Traceback' | tail -15
