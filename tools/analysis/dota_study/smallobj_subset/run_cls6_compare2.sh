#!/bin/bash
set -e
REPO=/home/cx/cx_dir/projects/model_research/deimv2_daod
cd "$REPO"
source /home/cx/miniconda3/etc/profile.d/conda.sh
conda activate deimv2
export PYTHONPATH=/tmp/smallobj_eval:"$REPO"

# Pin the idle RTX 4090D by UUID (physical GPU 2); nvidia-smi index mapping is
# unreliable here, so UUID is the only safe selector. CUDA sees it as device 0.
export CUDA_VISIBLE_DEVICES=GPU-3f1cb04c-7a4b-8fdc-f31f-8f22da34a075

FULL="$REPO/outputs/dota15_sp_ft_rep3/best_stg2.pth"
CLS="$REPO/outputs/dota15_cls6/last_with_meta.pth"
CFG=configs/custom_obb/dota15/sp_ft_rep3.yml

echo "=== GPU check ==="
python -c 'import torch; print("device:", torch.cuda.get_device_name(0), "count:", torch.cuda.device_count())'

echo "=== eval FULL-CLASS (best_stg2) ==="
date
python /tmp/smallobj_eval/eval_checkpoint_ap.py \
  --ckpt "$FULL" --name cls6_fullcls --config "$CFG" \
  --img-dir /data/cx_dir/project_data/model_test/small_cls6/val_1024/images \
  --gt-dir /data/cx_dir/project_data/model_test/small_cls6/val_1024/labelTxt \
  --device cuda:0 2>&1 | grep -E 'cls6_fullcls|wrote|Error|Traceback'
echo "=== eval 6-CLASS (last_with_meta) ==="
date
python /tmp/smallobj_eval/eval_checkpoint_ap.py \
  --ckpt "$CLS" --name cls6_only6 --config "$CFG" \
  --img-dir /data/cx_dir/project_data/model_test/small_cls6/val_1024/images \
  --gt-dir /data/cx_dir/project_data/model_test/small_cls6/val_1024/labelTxt \
  --device cuda:0 2>&1 | grep -E 'cls6_only6|wrote|Error|Traceback'
echo "=== DONE ==="
date
