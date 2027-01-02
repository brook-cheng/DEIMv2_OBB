#!/usr/bin/env bash
# Run one work_cls5 ablation as a single-GPU (batch4, FP32) job.
# Usage: run_work_cls5_job.sh <165|168|local> <config_name> <GPU_UUID>
# config_name is the suffix of wcls5_<name>.yml (e.g. baseline, dA1_outkd).
# The runtime config is selected from out/work_cls5_runtime_configs/<host>/.
set -uo pipefail

HOST="${1:?host 165 or 168 required}"
NAME="${2:?config name required}"
GPU_UUID="${3:?GPU UUID required}"

case "$HOST" in
  165) REPO="${WORK_CLS5_REPO:-/home/cx/cx_dir/projects/deimv2_daod}" ;;
  168) REPO="${WORK_CLS5_REPO:-/home/cx/cx_dir/projects/model_research/deimv2_daod}" ;;
  local) REPO="${WORK_CLS5_REPO:-/mnt/d/cx/thired/deimv2_daod}" ;;
  *) echo "unsupported host: $HOST" >&2; exit 2 ;;
esac
if [ "$HOST" = "local" ]; then
  CONDA_SH="${WORK_CLS5_CONDA_SH:-/home/cx/apps/miniconda3/etc/profile.d/conda.sh}"
else
  CONDA_SH="${WORK_CLS5_CONDA_SH:-/home/cx/miniconda3/etc/profile.d/conda.sh}"
fi

# shellcheck disable=SC1090
source "$CONDA_SH"
conda activate deimv2 || { echo "ABORT: conda activate deimv2 failed"; exit 1; }
cd "$REPO" || exit 1
export PYTHONUNBUFFERED=1

# Enable Comet logging when a key file is present. The key file is never
# committed; it is provisioned per host with mode 600. Without it training
# still runs with local logs only.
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
STATUS="$STATUS_DIR/${NAME}.status"
mkdir -p "$OUT" "$STATUS_DIR" || exit 1

log() { echo "$(date '+%F %T') $*" | tee -a "$STATUS" >> "$OUT/launch.log"; }

# A config can be claimed by a pool (outputs/work_cls5_status/<name>.claim).
# Only the pool whose token matches the claim may launch it; older sequential
# queues without WORK_CLS5_POOL_TOKEN skip the config instead of duplicating it.
CLAIM="$STATUS_DIR/${NAME}.claim"
if [ -f "$CLAIM" ]; then
  claimed_by="$(head -1 "$CLAIM" 2>/dev/null || true)"
  if [ "${WORK_CLS5_POOL_TOKEN:-}" != "$claimed_by" ]; then
    log "JOB_SKIP_CLAIMED host=$HOST name=$NAME claimed_by=$claimed_by caller_token=${WORK_CLS5_POOL_TOKEN:-none}"
    exit 0
  fi
fi

if [ ! -f "$CFG" ]; then
  log "ABORT_MISSING_CONFIG host=$HOST name=$NAME cfg=$CFG"
  exit 1
fi
if [ "$NAME" = "dA1_outkd" ] && [ ! -f "$REPO/ckpts/work_cls5_yolo11x_obb_teacher_best.pt" ]; then
  log "ABORT_MISSING_TEACHER host=$HOST name=$NAME"
  exit 1
fi
free_mib=$(nvidia-smi --query-gpu=uuid,memory.free --format=csv,noheader,nounits 2>/dev/null \
  | awk -F',' -v g="$GPU_UUID" '{gsub(/^ +| +$/,"",$1); gsub(/^ +| +$/,"",$2); if ($1==g) print $2}' | head -1)
if [ -z "${free_mib:-}" ]; then
  log "ABORT_GPU_NOT_FOUND host=$HOST name=$NAME gpu=$GPU_UUID"
  exit 1
fi
need_free="${NEED_FREE_MIB:-12000}"
if [ "$free_mib" -lt "$need_free" ]; then
  log "ABORT_LOW_FREE host=$HOST name=$NAME gpu=$GPU_UUID free=$free_mib need=$need_free"
  exit 1
fi
if pgrep -af "tools/train/train.py.*work_cls5_runtime_configs/${HOST}/wcls5_${NAME}.yml" >/dev/null; then
  log "ABORT_ALREADY_RUNNING host=$HOST name=$NAME"
  pgrep -af "tools/train/train.py.*work_cls5_runtime_configs/${HOST}/wcls5_${NAME}.yml" | tee -a "$STATUS" >> "$OUT/launch.log"
  exit 1
fi

STAMP="$(date '+%Y%m%d_%H%M%S')"
if [ -f "$OUT/train.log" ]; then
  cp -p "$OUT/train.log" "$OUT/train.before_${STAMP}.log" || {
    log "ABORT_BACKUP_LOG host=$HOST name=$NAME"
    exit 1
  }
fi
RESUME_ARG=""
if [ -f "$OUT/last.pth" ] && [ "${RESUME:-auto}" = "auto" ]; then
  RESUME_ARG="--resume auto"
fi

log "JOB_START host=$HOST name=$NAME gpu=$GPU_UUID free_mib=$free_mib resume=${RESUME_ARG:-fresh} comet=${COMET_API_KEY:+enabled} cfg=$CFG out=$OUT"
CUDA_VISIBLE_DEVICES="$GPU_UUID" python -u tools/train/train.py \
  -c "$CFG" --device cuda:0 --seed=0 --output-dir "$OUT" $RESUME_ARG \
  2>&1 | tee "$OUT/train.log" >/dev/null
rc=${PIPESTATUS[0]}
echo "TRAIN_EXIT=$rc $(date '+%F %T')" >> "$OUT/train.log"
log "JOB_END host=$HOST name=$NAME rc=$rc"
exit "$rc"
