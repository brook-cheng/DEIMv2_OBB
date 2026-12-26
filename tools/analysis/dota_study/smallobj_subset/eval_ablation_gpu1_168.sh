#!/bin/bash
source /home/cx/miniconda3/etc/profile.d/conda.sh
conda activate deimv2
REPO=/home/cx/cx_dir/projects/model_research/deimv2_daod
cd "$REPO"
export PYTHONPATH=/tmp/smallobj_eval:"$REPO"
export CUDA_VISIBLE_DEVICES=GPU-d72ff2a7-3e9a-f8c7-7cd3-e54aee88d564
IMG=/data/cx_dir/project_data/model_test/small_cls6/val_1024/images
GT=/data/cx_dir/project_data/model_test/small_cls6/val_1024/labelTxt
CFG2=configs/custom_obb/dota15/s_fz_rep3_cls6_168_d1_sch2.yml
CFGT=configs/custom_obb/dota15/s_fz_rep3_cls6_168_d2_tinyformer.yml
echo "START GPU1 $(date)"
python /tmp/smallobj_eval/eval_checkpoint_ap.py --ckpt outputs/dota15_cls6_s_fz_d1_sch2/best_stg2.pth --name cls6_d1_sch2_best2 --config "$CFG2" --img-dir "$IMG" --gt-dir "$GT" --device cuda:0
echo "RC1=$? $(date)"
python /tmp/smallobj_eval/eval_checkpoint_ap.py --ckpt outputs/dota15_cls6_s_fz_d2_tinyformer/last.pth --name cls6_d2_tinyformer --config "$CFGT" --img-dir "$IMG" --gt-dir "$GT" --device cuda:0
echo "RC2=$? $(date)"
python /tmp/smallobj_eval/eval_checkpoint_ap.py --ckpt outputs/dota15_cls6_s_fz_d2_tinyformer/best_stg2.pth --name cls6_d2_tinyformer_best2 --config "$CFGT" --img-dir "$IMG" --gt-dir "$GT" --device cuda:0
echo "RC3=$? $(date)"
echo "ALL_GPU1_DONE"
