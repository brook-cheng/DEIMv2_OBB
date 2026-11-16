#!/bin/bash
set -u
W=/home/cx/cx_dir/work/dota_study
R=/home/cx/cx_dir/projects/deimv2_daod
PY=/home/cx/miniconda3/envs/deimv2/bin/python
CKPT=$R/outputs/dota15_sp_ft_rep3/best_stg2.pth
CFG=$R/configs/custom_obb/dota15/sp_ft_rep3.yml
IMG=/mnt/disk8t/cx_dir/data/datasets/DOTA-V1.5/split/val_1024/images
GT=/mnt/disk8t/cx_dir/data/datasets/DOTA-V1.5/split/val_1024/labelTxt
mkdir -p $W/fdr_sites $W/logs
export DEIM_REPO=$R

# GPU0: threshold .3 probe
CUDA_VISIBLE_DEVICES=0 $PY $R/tools/analysis/dota_study/dota_fdr_probe.py \
  --config $CFG --checkpoint $CKPT --img-dir $IMG --gt-dir $GT \
  --out $W/fdr_sites/fdr_val_t03_shard0.npz --device cuda:0 --batch-size 4 \
  --num-shards 2 --shard-index 0 --min-enc-iou 0.3 > $W/logs/fdr_t03_gpu0.log 2>&1 &
p0=$!

# GPU1: layerwise probe
CUDA_VISIBLE_DEVICES=1 $PY $R/tools/analysis/dota_study/dota_fdr_layers_probe.py \
  --config $CFG --checkpoint $CKPT --img-dir $IMG --gt-dir $GT \
  --out $W/fdr_sites/fdr_layers_val_shard1.npz --device cuda:0 --batch-size 4 \
  --num-shards 2 --shard-index 1 > $W/logs/fdr_layers_gpu1.log 2>&1 &
p1=$!
wait $p0 $p1
echo "FDR_EXTRA_DONE $(date)" > $W/fdr_extra_done
