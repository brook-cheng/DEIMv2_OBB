#!/bin/bash
cd /home/cx/cx_dir/projects/deimv2_daod || exit 1
echo "=== HEAD ==="
git log -1 --format='%h %ci %s'
echo "=== status ==="
git status --porcelain=v1 -uall | head -20
echo "=== left-right HEAD...origin/dev ==="
git rev-list --left-right --count HEAD...origin/dev
echo "=== probiou fix present? ==="
grep -n 'normalized_xywhr_to_pixel' engine/deim/obb_ops.py | head -3
grep -n 'img_size' engine/deim/matcher.py | head -3
echo "=== q_supplement scripts ==="
ls tools/analysis/dota_study/q_supplement/*.py 2>/dev/null | wc -l
echo "=== GPU 1 ==="
CUDA_VISIBLE_DEVICES=1 nvidia-smi --query-gpu=index,name,memory.used,memory.free --format=csv 2>/dev/null | tail -1
