#!/bin/bash
set -u
W=/home/cx/cx_dir/work/dota_study
R=/home/cx/cx_dir/projects/deimv2_daod
PY=/home/cx/miniconda3/envs/deimv2/bin/python
CKPT=$R/outputs/dota15_sp_ft_rep3/best_stg2.pth
CFG=$R/configs/custom_obb/dota15/sp_ft_rep3.yml
VAL_IMG=/mnt/disk8t/cx_dir/data/datasets/DOTA-V1.5/split/val_1024/images
VAL_GT=/mnt/disk8t/cx_dir/data/datasets/DOTA-V1.5/split/val_1024/labelTxt
TR_IMG=$W/train_p8_subset/images
TR_GT=/mnt/disk8t/cx_dir/data/datasets/DOTA-V1.5/split/train_1024/labelTxt
mkdir -p $W/logs
export DEIM_REPO=$R

run_shard() {
  local gpu=$1 shard=$2
  echo "GPU${gpu} val shard${shard} start $(date)" > "$W/logs/p8_gpu${gpu}.log"
  CUDA_VISIBLE_DEVICES=$gpu $PY $W/dota_p8_p9_probe.py \
    --config $CFG --checkpoint $CKPT --img-dir $VAL_IMG --gt-dir $VAL_GT \
    --out $W/p8_p9_val_shard${shard}.json --device cuda:0 --batch-size 4 \
    --num-shards 2 --shard-index $shard >> "$W/logs/p8_gpu${gpu}.log" 2>&1
  echo "GPU${gpu} val shard${shard} done $(date)" >> "$W/logs/p8_gpu${gpu}.log"
  echo "GPU${gpu} train shard${shard} start $(date)" >> "$W/logs/p8_gpu${gpu}.log"
  CUDA_VISIBLE_DEVICES=$gpu $PY $W/dota_p8_p9_probe.py \
    --config $CFG --checkpoint $CKPT --img-dir $TR_IMG --gt-dir $TR_GT \
    --out $W/p8_p9_train_shard${shard}.json --device cuda:0 --batch-size 4 \
    --num-shards 2 --shard-index $shard >> "$W/logs/p8_gpu${gpu}.log" 2>&1
  echo "GPU${gpu} train shard${shard} done $(date)" >> "$W/logs/p8_gpu${gpu}.log"
}

run_shard 0 0 &
p0=$!
run_shard 1 1 &
p1=$!
wait $p0 $p1
echo "ALL_DONE $(date)" > "$W/p8_dual_done"
