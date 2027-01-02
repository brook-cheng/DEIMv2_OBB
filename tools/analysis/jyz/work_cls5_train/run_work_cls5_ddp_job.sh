#!/usr/bin/env bash
# Optional 2-rank DDP job for work_cls5 when two spare GPUs are available.
# Global batch stays 4 (per-rank 2); sync_bn=true. Prefer single-GPU jobs
# while the GPUs can run different configs in parallel. If last.pth exists,
# a restart resumes in the same DDP mode with --resume auto.
# Usage: run_work_cls5_ddp_job.sh <165|168> <config_name> <GPU_UUID_A> <GPU_UUID_B> [port]
set -uo pipefail

HOST="${1:?host 165 or 168 required}"
NAME="${2:?config name required}"
UUID_A="${3:?first GPU UUID required}"
UUID_B="${4:?second GPU UUID required}"
PORT="${5:-7810}"

if [ "$UUID_A" = "$UUID_B" ]; then
  echo "ABORT: two distinct GPU UUIDs required for DDP" >&2
  exit 2
fi
case "$HOST" in
  165) REPO="${WORK_CLS5_REPO:-/home/cx/cx_dir/projects/deimv2_daod}" ;;
  168) REPO="${WORK_CLS5_REPO:-/home/cx/cx_dir/projects/model_research/deimv2_daod}" ;;
  *) echo "unsupported host: $HOST" >&2; exit 2 ;;
esac
CONDA_SH="${WORK_CLS5_CONDA_SH:-/home/cx/miniconda3/etc/profile.d/conda.sh}"

# shellcheck disable=SC1090
source "$CONDA_SH"
conda activate deimv2 || { echo "ABORT: conda activate deimv2 failed"; exit 1; }
cd "$REPO" || exit 1
export PYTHONUNBUFFERED=1

# Enable Comet logging when a key file is present (mode 600, never committed).
COMET_ENV="${WORK_CLS5_COMET_ENV:-$HOME/.config/work_cls5_comet.env}"
if [ -f "$COMET_ENV" ]; then
  while IFS='=' read -r key value; do
    if [ "$key" = "COMET_API_KEY" ] && [ -n "${value:-}" ]; then
      export COMET_API_KEY="$value"
    fi
  done < "$COMET_ENV"
fi

CFG="$REPO/out/work_cls5_runtime_configs/$HOST/wcls5_${NAME}.yml"
OUT="$REPO/outputs/work_cls5_${NAME}_960_90ep"
STATUS_DIR="$REPO/outputs/work_cls5_status"
STATUS="$STATUS_DIR/${NAME}_ddp.status"
mkdir -p "$OUT" "$STATUS_DIR" || exit 1
log() { echo "$(date '+%F %T') $*" | tee -a "$STATUS" >> "$OUT/launch.log"; }

[ -f "$CFG" ] || { log "ABORT_MISSING_CONFIG name=$NAME cfg=$CFG"; exit 1; }
if [ "$NAME" = "dA1_outkd" ] && [ ! -f "$REPO/ckpts/work_cls5_yolo11x_obb_teacher_best.pt" ]; then
  log "ABORT_MISSING_TEACHER name=$NAME"
  exit 1
fi
need_free="${NEED_FREE_MIB:-12000}"
for uuid in "$UUID_A" "$UUID_B"; do
  free_mib=$(nvidia-smi --query-gpu=uuid,memory.free --format=csv,noheader,nounits 2>/dev/null \
    | awk -F',' -v g="$uuid" '{gsub(/^ +| +$/,"",$1); gsub(/^ +| +$/,"",$2); if ($1==g) print $2}' | head -1)
  if [ -z "${free_mib:-}" ] || [ "$free_mib" -lt "$need_free" ]; then
    log "ABORT_LOW_FREE gpu=$uuid free=${free_mib:-unknown} need=$need_free"
    exit 1
  fi
done
if pgrep -af "tools/train/train.py.*work_cls5_runtime_configs/${HOST}/wcls5_${NAME}.yml" >/dev/null; then
  log "ABORT_ALREADY_RUNNING name=$NAME"
  exit 1
fi
STAMP="$(date '+%Y%m%d_%H%M%S')"
if [ -f "$OUT/train.log" ]; then
  cp -p "$OUT/train.log" "$OUT/train.before_${STAMP}.log" || exit 1
fi
RESUME_ARG=""
if [ -f "$OUT/last.pth" ] && [ "${RESUME:-auto}" = "auto" ]; then
  RESUME_ARG="--resume auto"
fi

log "DDP_JOB_START host=$HOST name=$NAME gpus=$UUID_A,$UUID_B port=$PORT global_batch=4 per_rank_batch=2 sync_bn=true resume=${RESUME_ARG:-fresh} comet=${COMET_API_KEY:+enabled}"
CUDA_VISIBLE_DEVICES="$UUID_A,$UUID_B" torchrun --standalone --nproc_per_node=2 \
  --master_port="$PORT" tools/train/train.py -c "$CFG" --seed=0 \
  --output-dir "$OUT" $RESUME_ARG -u sync_bn=true \
  2>&1 | tee "$OUT/train.log" >/dev/null
rc=${PIPESTATUS[0]}
echo "TRAIN_EXIT=$rc $(date '+%F %T')" >> "$OUT/train.log"
log "DDP_JOB_END host=$HOST name=$NAME rc=$rc"
exit "$rc"
