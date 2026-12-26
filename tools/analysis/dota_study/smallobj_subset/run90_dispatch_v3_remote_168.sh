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
echo "=== DISPATCH V3 START $(date) ==="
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

# --- GPU0 tiny, GPU1 qrefiner, GPU2 baseline ---
run_single ./configs/custom_obb/dota15/s_fz_rep3_cls6_168_d2_tinyformer.yml "$OUTTINY" "$GPU0" &
P_TINY=$!
run_single ./configs/custom_obb/dota15/s_fz_rep3_cls6_168_d3_qrefiner.yml "$OUTQ" "$GPU1" &
P_Q=$!
run_single ./configs/custom_obb/dota15/s_fz_rep3_cls6_168.yml "$OUTBASE" "$GPU2" &
P_BASE=$!

# --- d1_sch2 as 2-GPU DDP (total bs6 -> per-rank bs3, sync_bn) on GPU0+GPU1 spare memory ---
(
  mkdir -p "$OUTS2"
  echo "=== START d1_sch2 DDP $(date) ==="
  CUDA_VISIBLE_DEVICES="$GPU0,$GPU1" torchrun --standalone --nproc_per_node=2 --master_port=7791 tools/train/train.py -c ./configs/custom_obb/dota15/s_fz_rep3_cls6_168_d1_sch2.yml --seed=0 --output-dir "$OUTS2" -u sync_bn=true 2>&1 | tee "$OUTS2/train.log"
  rc=${PIPESTATUS[0]}
  echo "TRAIN_EXIT=$rc $(date)" | tee -a "$OUTS2/train.log"
  echo "=== END d1_sch2 rc=$rc $(date) ==="
) &
P_S2=$!
echo "PIDS tiny=$P_TINY qrefiner=$P_Q baseline=$P_BASE d1_sch2=$P_S2"

# --- after tiny + qrefiner + baseline finish: redhf DDP on GPU1+GPU2 (GPU1 shares with d1_sch2) ---
wait $P_TINY $P_Q $P_BASE
echo "=== tiny+qrefiner+baseline done $(date), starting redhf DDP on GPU1+GPU2 ==="
(
  mkdir -p "$OUTRED"
  echo "=== START redhf DDP $(date) ==="
  CUDA_VISIBLE_DEVICES="$GPU1,$GPU2" torchrun --standalone --nproc_per_node=2 --master_port=7790 tools/train/train.py -c ./configs/custom_obb/dota15/s_fz_rep3_cls6_168_d2_redhf.yml --seed=0 --output-dir "$OUTRED" 2>&1 | tee "$OUTRED/train.log"
  rc=${PIPESTATUS[0]}
  echo "TRAIN_EXIT=$rc $(date)" | tee -a "$OUTRED/train.log"
  echo "=== END redhf rc=$rc $(date) ==="
) &
P_RED=$!

# --- after d1_sch2 finishes: d1_sch1 on GPU0 ---
wait $P_S2
echo "=== d1_sch2 done $(date), starting d1_sch1 on GPU0 ==="
run_single ./configs/custom_obb/dota15/s_fz_rep3_cls6_168_d1_sch1.yml "$OUTS1" "$GPU0"
wait $P_RED
echo "=== ALL_90EP_V3_DONE $(date) ==="
