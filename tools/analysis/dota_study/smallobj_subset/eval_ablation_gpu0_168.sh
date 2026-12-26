#!/bin/bash
source /home/cx/miniconda3/etc/profile.d/conda.sh
conda activate deimv2
REPO=/home/cx/cx_dir/projects/model_research/deimv2_daod
cd "$REPO"
export PYTHONPATH=/tmp/smallobj_eval:"$REPO"
export CUDA_VISIBLE_DEVICES=GPU-46e7fddf-01e8-8cf4-e1cc-4d1ca473274a
IMG=/data/cx_dir/project_data/model_test/small_cls6/val_1024/images
GT=/data/cx_dir/project_data/model_test/small_cls6/val_1024/labelTxt
CFG1=configs/custom_obb/dota15/s_fz_rep3_cls6_168_d1_sch1.yml
CFG2=configs/custom_obb/dota15/s_fz_rep3_cls6_168_d1_sch2.yml
echo "START GPU0 $(date)"
python /tmp/smallobj_eval/eval_checkpoint_ap.py --ckpt outputs/dota15_cls6_s_fz_d1_sch1/last.pth --name cls6_d1_sch1 --config "$CFG1" --img-dir "$IMG" --gt-dir "$GT" --device cuda:0
echo "RC1=$? $(date)"
python /tmp/smallobj_eval/eval_checkpoint_ap.py --ckpt outputs/dota15_cls6_s_fz_d1_sch1/best_stg2.pth --name cls6_d1_sch1_best2 --config "$CFG1" --img-dir "$IMG" --gt-dir "$GT" --device cuda:0
echo "RC2=$? $(date)"
python /tmp/smallobj_eval/eval_checkpoint_ap.py --ckpt outputs/dota15_cls6_s_fz_d1_sch2/last.pth --name cls6_d1_sch2 --config "$CFG2" --img-dir "$IMG" --gt-dir "$GT" --device cuda:0
echo "RC3=$? $(date)"
echo "ALL_GPU0_DONE"
