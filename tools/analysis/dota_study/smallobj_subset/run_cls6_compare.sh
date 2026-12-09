#!/bin/bash
set -e
REPO=/home/cx/cx_dir/projects/model_research/deimv2_daod
cd "$REPO"
source /home/cx/miniconda3/etc/profile.d/conda.sh
conda activate deimv2
export PYTHONPATH=/tmp/smallobj_eval:"$REPO"

FULL="$REPO/outputs/dota15_sp_ft_rep3/best_stg2.pth"
CLS="$REPO/outputs/dota15_cls6/last.pth"
CFG=configs/custom_obb/dota15/sp_ft_rep3.yml

echo "=== eval FULL-CLASS (best_stg2) on cuda:2 ==="
date
CUDA_VISIBLE_DEVICES=2 python /tmp/smallobj_eval/eval_checkpoint_ap.py \
  --ckpt "$FULL" --name cls6_fullcls --config "$CFG" \
  --img-dir /data/cx_dir/project_data/model_test/small_cls6/val_1024/images \
  --gt-dir /data/cx_dir/project_data/model_test/small_cls6/val_1024/labelTxt \
  --device cuda:0 2>&1 | grep -E 'cls6_fullcls|wrote|Error|Traceback'
echo "=== eval 6-CLASS (last) on cuda:2 ==="
date
CUDA_VISIBLE_DEVICES=2 python /tmp/smallobj_eval/eval_checkpoint_ap.py \
  --ckpt "$CLS" --name cls6_only6 --config "$CFG" \
  --img-dir /data/cx_dir/project_data/model_test/small_cls6/val_1024/images \
  --gt-dir /data/cx_dir/project_data/model_test/small_cls6/val_1024/labelTxt \
  --device cuda:0 2>&1 | grep -E 'cls6_only6|wrote|Error|Traceback'
echo "=== DONE ==="
date
