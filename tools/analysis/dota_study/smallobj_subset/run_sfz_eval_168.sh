#!/bin/bash
set -e
REPO=/home/cx/cx_dir/projects/model_research/deimv2_daod
cd "$REPO"
source /home/cx/miniconda3/etc/profile.d/conda.sh
conda activate deimv2
export PYTHONPATH=/tmp/smallobj_eval:"$REPO"
export CUDA_VISIBLE_DEVICES=GPU-643f8af8-7116-890f-29e5-1d576aedacbb

CFG=configs/custom_obb/dota15/s_fz_rep3_cls6_168.yml
IMG=/data/cx_dir/project_data/model_test/small_cls6/val_1024/images
GT=/data/cx_dir/project_data/model_test/small_cls6/val_1024/labelTxt

echo "=== GPU check ==="
python -c 'import torch; print("device:", torch.cuda.get_device_name(0))'

echo "=== eval s_fz last.pth (epoch 49) ==="
date
python /tmp/smallobj_eval/eval_checkpoint_ap.py \
  --ckpt outputs/dota15_cls6_s_fz/last.pth --name cls6_sfz --config "$CFG" \
  --img-dir "$IMG" --gt-dir "$GT" --device cuda:0 2>&1 | grep -E '\[cls6_sfz\]|wrote|Error|Traceback'

echo "=== eval s_fz best_stg2.pth (epoch 48) ==="
date
python /tmp/smallobj_eval/eval_checkpoint_ap.py \
  --ckpt outputs/dota15_cls6_s_fz/best_stg2.pth --name cls6_sfz_best2 --config "$CFG" \
  --img-dir "$IMG" --gt-dir "$GT" --device cuda:0 2>&1 | grep -E '\[cls6_sfz_best2\]|wrote|Error|Traceback'

echo "=== DONE ==="
date
