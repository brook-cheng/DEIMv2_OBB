#!/bin/bash
set -u
REPO=/home/cx/cx_dir/projects/model_research/deimv2_daod
source /home/cx/miniconda3/etc/profile.d/conda.sh
conda activate deimv2
export COMET_API_KEY="$(bash -ic 'printf %s "$COMET_API_KEY"' 2>/dev/null)"
echo "COMET_KEY_LEN=${#COMET_API_KEY}"
GPU0=GPU-46e7fddf-01e8-8cf4-e1cc-4d1ca473274a
GPU1=GPU-d72ff2a7-3e9a-f8c7-7cd3-e54aee88d564
GPU2=GPU-3f1cb04c-7a4b-8fdc-f31f-8f22da34a075
cd "$REPO" || exit 1
exec >> /tmp/run90_dispatch.log 2>&1
echo "=== DISPATCH V2 START $(date) ==="
OUTRED="$REPO/outputs/dota15_cls6_s_fz_d2_redhf_90ep"
OUTBASE="$REPO/outputs/dota15_cls6_s_fz_90ep"
OUTTINY="$REPO/outputs/dota15_cls6_s_fz_d2_tinyformer_90ep"
OUTQ="$REPO/outputs/dota15_cls6_s_fz_d3_qrefiner_90ep"
OUTS1="$REPO/outputs/dota15_cls6_s_fz_d1_sch1_90ep"
OUTS2="$REPO/outputs/dota15_cls6_s_fz_d1_sch2_90ep"

run_single() {
  local cfg="$1"; local out="$2"; local gpu="$3"
  mkdir -p "$out"
  echo "=== START $cfg $(date) on $gpu ==="
  CUDA_VISIBLE_DEVICES="$gpu" python tools/train/train.py -c "$cfg" --device cuda:0 --seed=0 --output-dir "$out" 2>&1 | tee "$out/train.log"
  local rc=${PIPESTATUS[0]}
  echo "TRAIN_EXIT=$rc $(date)" | tee -a "$out/train.log"
  echo "=== END $cfg rc=$rc $(date) ==="
}

# --- GPU0: d2_tinyformer (short, single GPU bs6) ---
run_single ./configs/custom_obb/dota15/s_fz_rep3_cls6_168_d2_tinyformer.yml "$OUTTINY" "$GPU0" &
P_TINY=$!
# --- GPU1: d3_qrefiner (short, single GPU bs6) ---
run_single ./configs/custom_obb/dota15/s_fz_rep3_cls6_168_d3_qrefiner.yml "$OUTQ" "$GPU1" &
P_Q=$!
# --- GPU2: baseline -> d1_sch2 ---
(
  run_single ./configs/custom_obb/dota15/s_fz_rep3_cls6_168.yml "$OUTBASE" "$GPU2"
  run_single ./configs/custom_obb/dota15/s_fz_rep3_cls6_168_d1_sch2.yml "$OUTS2" "$GPU2"
  echo "=== GPU2 chain done $(date) ==="
) &
P_GPU2=$!
echo "PIDS tiny=$P_TINY qrefiner=$P_Q gpu2=$P_GPU2"

# --- after tiny + qrefiner finish: redhf bs6 DDP on GPU0+GPU1 ---
wait $P_TINY $P_Q
echo "=== tiny+qrefiner done $(date), starting redhf DDP on GPU0+GPU1 ==="
(
  mkdir -p "$OUTRED"
  echo "=== START redhf DDP $(date) ==="
  CUDA_VISIBLE_DEVICES="$GPU0,$GPU1" torchrun --standalone --nproc_per_node=2 --master_port=7790 tools/train/train.py -c ./configs/custom_obb/dota15/s_fz_rep3_cls6_168_d2_redhf.yml --seed=0 --output-dir "$OUTRED" 2>&1 | tee "$OUTRED/train.log"
  rc=${PIPESTATUS[0]}
  echo "TRAIN_EXIT=$rc $(date)" | tee -a "$OUTRED/train.log"
  echo "=== END redhf rc=$rc $(date) ==="
) &
P_RED=$!
wait $P_RED
echo "=== redhf done $(date), starting d1_sch1 on GPU0 ==="
run_single ./configs/custom_obb/dota15/s_fz_rep3_cls6_168_d1_sch1.yml "$OUTS1" "$GPU0"
wait $P_GPU2
echo "=== ALL_90EP_V2_DONE $(date) ==="
