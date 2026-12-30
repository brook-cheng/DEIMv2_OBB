#!/usr/bin/env bash
# Launch D6 TASI as 2-rank DDP on GPU0+GPU1 (global batch 6, per-rank batch 3).
# 2026-12-30: run alongside the resumed d2_redhf on the same two 4080S cards.
# The old queued single-GPU D6 stage must be paused separately before starting
# this script so it cannot start a duplicate run after d4_gauss finishes.

REPO=/home/cx/cx_dir/projects/model_research/deimv2_daod
STATE_DIR="$REPO/outputs/dota15_cls6_s_fz_recovery_20261230_d6"
LOG="$STATE_DIR/dispatch.log"
STATUS="$STATE_DIR/status.log"
STAMP="$(date '+%Y%m%d_%H%M%S')"

cd "$REPO" || exit 1
mkdir -p "$STATE_DIR" || exit 1
cp -p "$0" "$STATE_DIR/run_d6_tasi_ddp2_remote_168.sh" 2>/dev/null || true
exec >> "$LOG" 2>&1
: > "$STATUS"

log() { echo "$(date '+%F %T') $*"; }
mark() { echo "$(date '+%F %T') $*" >> "$STATUS"; }

source /home/cx/miniconda3/etc/profile.d/conda.sh
conda activate deimv2 || { log "ABORT: conda activate deimv2 failed"; mark "ABORT_CONDA"; exit 1; }
export PYTHONUNBUFFERED=1
unset COMET_API_KEY

GPU0=GPU-46e7fddf-01e8-8cf4-e1cc-4d1ca473274a
GPU1=GPU-d72ff2a7-3e9a-f8c7-7cd3-e54aee88d564
CFG="./configs/custom_obb/dota15/s_fz_rep3_cls6_168_d6_tasi.yml"
OUT="$REPO/outputs/dota15_cls6_s_fz_d6_tasi_90ep"
PORT=7793

gpu_free_mib() {
  local gpu="$1"
  nvidia-smi --query-gpu=uuid,memory.free --format=csv,noheader,nounits 2>/dev/null \
    | awk -F',' -v g="$gpu" '{gsub(/ /,"",$1); gsub(/ /,"",$2); if ($1==g) print $2}' | head -1
}

log "===== D6 DDP2 LAUNCH $(date '+%F %T') stamp=$STAMP ====="
mark "D6_DDP2_LAUNCH_BEGIN $(date '+%F %T')"

if [ ! -f "$CFG" ]; then
  log "ABORT: missing config $CFG"
  mark "ABORT_MISSING_CONFIG"
  exit 1
fi
if [ -f "$OUT/last.pth" ]; then
  log "ABORT: existing checkpoint $OUT/last.pth for fresh D6"
  mark "ABORT_EXISTING_CKPT"
  exit 1
fi
if pgrep -af 'tools/train/train.py.*s_fz_rep3_cls6_168_d6_tasi.yml' >/dev/null; then
  log "ABORT: D6 training process already running:"
  pgrep -af 'tools/train/train.py.*s_fz_rep3_cls6_168_d6_tasi.yml' || true
  mark "ABORT_D6_ALREADY_RUNNING"
  exit 1
fi

free0="$(gpu_free_mib "$GPU0")"
free1="$(gpu_free_mib "$GPU1")"
log "Preflight free MiB: GPU0=${free0:-unknown} GPU1=${free1:-unknown}"
log "d2_redhf process: $(pgrep -af 'tools/train/train.py.*s_fz_rep3_cls6_168_d2_redhf.yml' | head -2 | tr '\n' ';')"
if [ "${free0:-0}" -lt 13000 ] || [ "${free1:-0}" -lt 13000 ]; then
  log "ABORT: free memory below 13,000 MiB on GPU0 or GPU1"
  mark "ABORT_LOW_FREE GPU0=${free0:-unknown} GPU1=${free1:-unknown}"
  exit 1
fi

mkdir -p "$OUT" || { mark "ABORT_MKDIR"; exit 1; }
if [ -f "$OUT/train.log" ]; then
  cp -p "$OUT/train.log" "$OUT/train.before_d6_ddp2_${STAMP}.log" || { mark "ABORT_BACKUP_LOG"; exit 1; }
fi

mark "D6_DDP2_START $(date '+%F %T') gpus=GPU0+GPU1 port=$PORT per_rank_batch=3 sync_bn=true"
log "Launching D6 TASI DDP2: CUDA_VISIBLE_DEVICES=GPU0,GPU1 torchrun --nproc_per_node=2 port=$PORT -u sync_bn=true"

CUDA_VISIBLE_DEVICES="$GPU0,$GPU1" torchrun --standalone --nproc_per_node=2 --master_port="$PORT" \
  "$REPO/tools/train/train.py" -c "$CFG" --seed=0 --output-dir "$OUT" -u sync_bn=true \
  2>&1 | tee "$OUT/train.log" >/dev/null
rc=${PIPESTATUS[0]}
echo "TRAIN_EXIT=$rc $(date '+%F %T')" >> "$OUT/train.log"
mark "D6_DDP2_END rc=$rc $(date '+%F %T')"
log "===== D6 DDP2 DONE rc=$rc $(date '+%F %T') ====="
exit "$rc"
