#!/usr/bin/env bash
# Launch the A1 output-level distillation 90-epoch run on 168 (single GPU).
#
# The versioned config keeps the author's workstation paths for teacher_ckpt and
# teacher_source.  On 168 the same artifacts live under /data/cx_dir, so override
# only those two values via the repository's YAML update mechanism.  All other
# model/data/loss settings remain identical to the A1 config.
#
# Usage on 168:
#   bash tools/analysis/dota_study/smallobj_subset/run_dA1_outkd_remote_168.sh --check
#   bash tools/analysis/dota_study/smallobj_subset/run_dA1_outkd_remote_168.sh [GPU_INDEX] [auto]
#
# Defaults: GPU_INDEX=2 (4090D 48GB), fresh run.  Pass "auto" as the second
# argument to resume an interrupted run with --resume auto.

set -u

REPO=/home/cx/cx_dir/projects/model_research/deimv2_daod
CFG="./configs/custom_obb/dota15/s_fz_rep3_cls6_168_dA1_outkd.yml"
OUT="$REPO/outputs/dota15_cls6_s_fz_dA1_outkd_90ep"
TEACHER_CKPT=/data/cx_dir/projects/model_research/yolo11_teacher/runs/yolo11x_teacher_small_cls6_16cls_100ep_b6_ddp2_seed0/weights/best.pt
TEACHER_SRC=/data/cx_dir/projects/model_research/yolo11_teacher/ultralytics_update
DINO_CKPT="./ckpts/dinov3_vits16_pretrain_lvd1689m-08c60483.pth"
TRAIN_IMG=/data/cx_dir/project_data/model_test/small_cls6/train_1024/images
TRAIN_ANN=/data/cx_dir/project_data/model_test/small_cls6/train_1024/labelTxt
VAL_IMG=/data/cx_dir/project_data/model_test/small_cls6/val_1024/images
VAL_ANN=/data/cx_dir/project_data/model_test/small_cls6/val_1024/labelTxt
NEED_FREE_MIB="${A1_NEED_FREE_MIB:-22000}"

DRY_RUN=0
if [ "${1:-}" = "--check" ]; then
  DRY_RUN=1
  shift
fi
GPU_INDEX="${1:-2}"
RESUME_MODE="${2:-}"
STAMP="$(date '+%Y%m%d_%H%M%S')"

cd "$REPO" || exit 1

log() { echo "$(date '+%F %T') $*"; }
mark() { echo "$(date '+%F %T') $*" >> "$OUT/status.log"; }

# Resolve the GPU index to its UUID; CUDA_VISIBLE_DEVICES then exposes it as cuda:0.
GPU_UUID="$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader 2>/dev/null \
  | awk -F',' -v i="$GPU_INDEX" '{gsub(/ /,"",$1); gsub(/^ +| +$/,"",$2); if ($1==i) print $2}' | head -1)"
GPU_FREE_MIB="$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits 2>/dev/null \
  | awk -F',' -v i="$GPU_INDEX" '{gsub(/ /,"",$1); gsub(/ /,"",$2); if ($1==i) print $2}' | head -1)"

if [ "$DRY_RUN" -eq 0 ]; then
  mkdir -p "$OUT" || { echo "ABORT: cannot create $OUT"; exit 1; }
  cp -p "$0" "$OUT/run_dA1_outkd_remote_168.sh" 2>/dev/null || true
  exec >> "$OUT/launch.log" 2>&1
  : > "$OUT/status.log"
fi

log "===== A1 OUTKD LAUNCH/CHECK $(date '+%F %T') stamp=$STAMP dry_run=$DRY_RUN ====="
log "GPU_INDEX=$GPU_INDEX GPU_UUID=${GPU_UUID:-unknown} GPU_FREE_MIB=${GPU_FREE_MIB:-unknown} resume=${RESUME_MODE:-no}"

preflight_fail=0
for pair in \
  "config:$CFG" \
  "teacher_ckpt:$TEACHER_CKPT" \
  "dino_ckpt:$DINO_CKPT"; do
  name=${pair%%:*}; path=${pair#*:}
  if [ ! -f "$path" ]; then
    log "ABORT: missing file [$name] $path"
    preflight_fail=1
  else
    log "OK file [$name] $path"
  fi
done
for pair in \
  "teacher_source:$TEACHER_SRC" \
  "train_images:$TRAIN_IMG" \
  "train_labels:$TRAIN_ANN" \
  "val_images:$VAL_IMG" \
  "val_labels:$VAL_ANN"; do
  name=${pair%%:*}; path=${pair#*:}
  if [ ! -d "$path" ]; then
    log "ABORT: missing directory [$name] $path"
    preflight_fail=1
  else
    log "OK dir [$name] $path"
  fi
done

if [ -z "${GPU_UUID:-}" ]; then
  log "ABORT: GPU index $GPU_INDEX not found"
  preflight_fail=1
fi
if [ -n "$RESUME_MODE" ] && [ "$RESUME_MODE" != "auto" ]; then
  log "ABORT: second argument must be 'auto' when resuming, got '$RESUME_MODE'"
  preflight_fail=1
fi
if pgrep -af 'tools/train/train.py.*s_fz_rep3_cls6_168_dA1_outkd.yml' >/dev/null; then
  log "ABORT: an A1 training process is already running:"
  pgrep -af 'tools/train/train.py.*s_fz_rep3_cls6_168_dA1_outkd.yml' || true
  preflight_fail=1
fi
if [ "$RESUME_MODE" = "auto" ]; then
  if [ ! -s "$OUT/last.pth" ]; then
    log "ABORT: resume requested but $OUT/last.pth is missing/empty"
    preflight_fail=1
  fi
else
  if [ -f "$OUT/last.pth" ]; then
    log "ABORT: fresh run requested but $OUT/last.pth already exists"
    preflight_fail=1
  fi
fi

if [ "$preflight_fail" -ne 0 ]; then
  log "PREFLIGHT_FAILED"
  [ "$DRY_RUN" -eq 0 ] && mark "PREFLIGHT_FAILED"
  exit 1
fi

if [ "$DRY_RUN" -eq 1 ]; then
  log "CHECK_ONLY: readiness checks passed (GPU memory check skipped in --check mode)"
  log "PLANNED_CMD: CUDA_VISIBLE_DEVICES=$GPU_UUID python -u tools/train/train.py -c $CFG --device cuda:0 --seed=0 --output-dir $OUT [-u DEIMCriterion.output_kd.teacher_ckpt=$TEACHER_CKPT DEIMCriterion.output_kd.teacher_source=$TEACHER_SRC]"
  echo "A1_CHECK_OK"
  exit 0
fi

# A single nvidia-smi sample can briefly dip while another job transitions
# between epochs, so require three consecutive samples above the threshold.
stable_free=1
for sample in 1 2 3; do
  cur_free="$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits 2>/dev/null \
    | awk -F',' -v i="$GPU_INDEX" '{gsub(/ /,"",$1); gsub(/ /,"",$2); if ($1==i) print $2}' | head -1)"
  log "GPU_FREE_SAMPLE sample=$sample gpu=$GPU_INDEX free_mib=${cur_free:-unknown} need_mib=$NEED_FREE_MIB"
  if [ "${cur_free:-0}" -lt "$NEED_FREE_MIB" ]; then
    stable_free=0
  fi
  [ "$sample" -lt 3 ] && sleep 3
done
if [ "$stable_free" -ne 1 ]; then
  log "ABORT: GPU$GPU_INDEX free memory was not consistently >= ${NEED_FREE_MIB}MiB across three samples (another job may still be running)"
  mark "ABORT_LOW_FREE gpu=$GPU_INDEX need=$NEED_FREE_MIB"
  exit 1
fi

# Comet is optional and does not affect training metrics.  Use the interactive
# shell's key when present, matching the original 90-epoch dispatcher, but never
# fail the run if it is unavailable.
COMET_API_KEY="$(bash -ic 'printf %s "$COMET_API_KEY"' 2>/dev/null)"
if [ -n "$COMET_API_KEY" ]; then
  export COMET_API_KEY
  log "Comet key detected; Comet logging enabled"
else
  unset COMET_API_KEY
  log "Comet key not available; continuing with local logs only"
fi
export PYTHONUNBUFFERED=1

if [ -f "$OUT/train.log" ]; then
  cp -p "$OUT/train.log" "$OUT/train.before_launch_${STAMP}.log" || {
    log "ABORT: failed to archive previous train.log"
    mark "ABORT_BACKUP_LOG"
    exit 1
  }
fi

mark "A1_START $(date '+%F %T') gpu=$GPU_INDEX resume=${RESUME_MODE:-fresh}"
log "Launching A1 outkd: gpu=$GPU_INDEX ($GPU_UUID) free=${GPU_FREE_MIB}MiB out=$OUT resume=${RESUME_MODE:-fresh}"
CMD=(
  python -u tools/train/train.py
  -c "$CFG"
  --device cuda:0
  --seed=0
  --output-dir "$OUT"
  -u
  "DEIMCriterion.output_kd.teacher_ckpt=$TEACHER_CKPT"
  "DEIMCriterion.output_kd.teacher_source=$TEACHER_SRC"
)
if [ "$RESUME_MODE" = "auto" ]; then
  CMD+=("--resume" auto)
fi
log "CMD: CUDA_VISIBLE_DEVICES=$GPU_UUID ${CMD[*]}"
CUDA_VISIBLE_DEVICES="$GPU_UUID" "${CMD[@]}" 2>&1 | tee "$OUT/train.log" >/dev/null
rc=${PIPESTATUS[0]}
echo "TRAIN_EXIT=$rc $(date '+%F %T')" >> "$OUT/train.log"
log "===== A1 OUTKD DONE rc=$rc $(date '+%F %T') ====="
mark "A1_END rc=$rc $(date '+%F %T')"
exit "$rc"
