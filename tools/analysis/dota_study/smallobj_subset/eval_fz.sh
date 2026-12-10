#!/bin/bash
set -e
REPO=/home/cx/cx_dir/projects/model_research/deimv2_daod
cd "$REPO"
source /home/cx/miniconda3/etc/profile.d/conda.sh
conda activate deimv2
export PYTHONPATH=/tmp/smallobj_eval:"$REPO"
export CUDA_VISIBLE_DEVICES=GPU-3f1cb04c-7a4b-8fdc-f31f-8f22da34a075

FZ="$REPO/outputs/dota15_cls6_sp_fz/last.pth"
CFG=configs/custom_obb/dota15/sp_fz_rep3_cls6_168.yml

echo "=== GPU check ==="
python -c 'import torch; print("device:", torch.cuda.get_device_name(0))'
echo "=== eval FZ (frozen backbone, last epoch 49) ==="
date
python /tmp/smallobj_eval/eval_checkpoint_ap.py \
  --ckpt "$FZ" --name cls6_fz --config "$CFG" \
  --img-dir /data/cx_dir/project_data/model_test/small_cls6/val_1024/images \
  --gt-dir /data/cx_dir/project_data/model_test/small_cls6/val_1024/labelTxt \
  --device cuda:0 2>&1 | grep -E 'cls6_fz|wrote|Error|Traceback'
echo "=== DONE ==="
date
