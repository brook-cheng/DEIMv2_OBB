#!/bin/bash
cd /mnt/disk8t/cx_dir/projects/deimv2_daod
grep -n 'VAL_IMG_DIR\|VAL_PATCH_GT\|OUT_ROOT' tools/analysis/dota_study/smallobj_infer/common.py | head -10
