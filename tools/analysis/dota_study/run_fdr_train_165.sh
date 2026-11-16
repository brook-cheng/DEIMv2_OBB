#!/bin/bash
set -u
W=/home/cx/cx_dir/work/dota_study
R=/home/cx/cx_dir/projects/deimv2_daod
PY=/home/cx/miniconda3/envs/deimv2/bin/python
CKPT=$R/outputs/dota15_sp_ft_rep3/best_stg2.pth
CFG=$R/configs/custom_obb/dota15/sp_ft_rep3.yml
IMG=/mnt/disk8t/cx_dir/data/datasets/DOTA-V1.5/split/train_1024/images
GT=/mnt/disk8t/cx_dir/data/datasets/DOTA-V1.5/split/train_1024/labelTxt
OUT=$W/fdr_sites
mkdir -p $OUT $W/logs
export DEIM_REPO=$R

run() {
  local gpu=$1 shard=$2
  echo "GPU${gpu} fdr train shard${shard} start $(date)" > "$W/logs/fdr_train_gpu${gpu}.log"
  CUDA_VISIBLE_DEVICES=$gpu $PY $R/tools/analysis/dota_study/dota_fdr_probe.py \
    --config $CFG --checkpoint $CKPT --img-dir $IMG --gt-dir $GT \
    --out $OUT/fdr_trainfull_shard${shard}.npz --device cuda:0 --batch-size 4 \
    --num-shards 2 --shard-index $shard >> "$W/logs/fdr_train_gpu${gpu}.log" 2>&1
  echo "GPU${gpu} fdr train shard${shard} done $(date)" >> "$W/logs/fdr_train_gpu${gpu}.log"
}
run 0 0 &
p0=$!
run 1 1 &
p1=$!
wait $p0 $p1
echo "FDR_TRAIN_DONE $(date)" > $W/fdr_train_done
