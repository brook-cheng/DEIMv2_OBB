#!/usr/bin/env bash
# 2026-12-30 continuation dispatcher after the d2_redhf OOM on 168.
#
# Resumes only the interrupted d2 -> d7/d8 branch:
#   - d2_redhf 2-rank DDP on GPU0+GPU1 alone (--resume auto; last.pth is epoch 4)
#   - after d2 finishes successfully: d8_fbrt on GPU0 and d7_hfsp on GPU1 (fresh)
#
# The still-running GPU2 chain (d4_gauss -> d6_tasi) is owned by the existing
# run90_recovery tmux session and is deliberately not touched here.
# Old logs are copied aside before train.log is reopened; checkpoints are not edited.

REPO=/home/cx/cx_dir/projects/model_research/deimv2_daod
STATE_DIR="$REPO/outputs/dota15_cls6_s_fz_recovery_20261230_d2"
LOG="$STATE_DIR/dispatch.log"
STATUS="$STATE_DIR/status.log"
STAMP="$(date '+%Y%m%d_%H%M%S')"

cd "$REPO" || exit 1
mkdir -p "$STATE_DIR" || exit 1
cp -p "$0" "$STATE_DIR/run90_resume_d2_v7_remote_168.sh" 2>/dev/null || true
exec >> "$LOG" 2>&1
: > "$STATUS"

log() { echo "$(date '+%F %T') $*"; }
mark() { echo "$(date '+%F %T') $*" >> "$STATUS"; }

source /home/cx/miniconda3/etc/profile.d/conda.sh
conda activate deimv2 || { log "ABORT: conda activate deimv2 failed"; mark "ABORT_CONDA"; exit 1; }
export PYTHONUNBUFFERED=1
# Keep the same non-interactive behavior as the original 90-epoch runs.
unset COMET_API_KEY

GPU0=GPU-46e7fddf-01e8-8cf4-e1cc-4d1ca473274a
GPU1=GPU-d72ff2a7-3e9a-f8c7-7cd3-e54aee88d564

CFG_DIR=./configs/custom_obb/dota15
CFG_RED="$CFG_DIR/s_fz_rep3_cls6_168_d2_redhf.yml"
CFG_D7="$CFG_DIR/s_fz_rep3_cls6_168_d7_hfsp.yml"
CFG_D8="$CFG_DIR/s_fz_rep3_cls6_168_d8_fbrt.yml"

OUTRED="$REPO/outputs/dota15_cls6_s_fz_d2_redhf_90ep"
OUTD7="$REPO/outputs/dota15_cls6_s_fz_d7_hfsp_90ep"
OUTD8="$REPO/outputs/dota15_cls6_s_fz_d8_fbrt_90ep"

gpu_free_mib() {
  local gpu="$1"
  nvidia-smi --query-gpu=uuid,memory.free --format=csv,noheader,nounits 2>/dev/null \
    | awk -F',' -v g="$gpu" '{gsub(/ /,"",$1); gsub(/ /,"",$2); if ($1==g) print $2}' | head -1
}

wait_free() {
  local gpu="$1" need="$2" timeout="$3"
  local start now free
  start=$(date +%s)
  while true; do
    free=$(gpu_free_mib "$gpu")
    if [ "${free:-0}" -ge "$need" ]; then
      log "GPU_FREE_OK gpu=$gpu free_mib=${free} need_mib=${need}"
      return 0
    fi
    now=$(date +%s)
    if [ $((now - start)) -ge "$timeout" ]; then
      log "GPU_FREE_TIMEOUT gpu=$gpu free_mib=${free:-unknown} need_mib=$need"
      return 1
    fi
    log "WAIT_GPU_FREE gpu=$gpu free_mib=${free:-unknown} need_mib=$need"
    sleep 20
  done
}

backup_logs() {
  local name="$1" out="$2" f base
  for f in train.log log.txt; do
    if [ -f "$out/$f" ]; then
      base="${f%.*}"
      cp -p "$out/$f" "$out/${base}.before_d2_resume_${STAMP}.${f##*.}" || return 1
    fi
  done
  log "[$name] old logs archived with stamp $STAMP"
  return 0
}

run_single() {
  local name="$1" cfg="$2" gpu="$3" out="$4"
  shift 4
  mkdir -p "$out" || return 1
  log "[$name] START $(date '+%F %T') gpu=$gpu cfg=$cfg out=$out args=$*"
  mark "$name START $(date '+%F %T')"
  CUDA_VISIBLE_DEVICES="$gpu" python -u tools/train/train.py -c "$cfg" --device cuda:0 --seed=0 --output-dir "$out" "$@" 2>&1 | tee "$out/train.log" >/dev/null
  local rc=${PIPESTATUS[0]}
  echo "TRAIN_EXIT=$rc $(date '+%F %T')" >> "$out/train.log"
  log "[$name] END rc=$rc $(date '+%F %T')"
  mark "$name END rc=$rc $(date '+%F %T')"
  return "$rc"
}

run_ddp() {
  local name="$1" cfg="$2" port="$3" out="$4"
  shift 4
  mkdir -p "$out" || return 1
  log "[$name] START $(date '+%F %T') DDP gpus=GPU0+GPU1 port=$port cfg=$cfg out=$out args=$*"
  mark "$name START $(date '+%F %T')"
  CUDA_VISIBLE_DEVICES="$GPU0,$GPU1" torchrun --standalone --nproc_per_node=2 --master_port="$port" \
    "$REPO/tools/train/train.py" -c "$cfg" --seed=0 --output-dir "$out" "$@" 2>&1 | tee "$out/train.log" >/dev/null
  local rc=${PIPESTATUS[0]}
  echo "TRAIN_EXIT=$rc $(date '+%F %T')" >> "$out/train.log"
  log "[$name] END rc=$rc $(date '+%F %T')"
  mark "$name END rc=$rc $(date '+%F %T')"
  return "$rc"
}

# ---------------------------------------------------------------- preflight
mark "D2_RESUME_START $(date '+%F %T')"
log "===== D2 RESUME START $(date '+%F %T') stamp=$STAMP ====="

for cfg in "$CFG_RED" "$CFG_D7" "$CFG_D8"; do
  if [ ! -f "$cfg" ]; then
    log "ABORT: missing config $cfg"
    mark "ABORT_MISSING_CONFIG $cfg"
    exit 1
  fi
done
if [ ! -s "$OUTRED/last.pth" ]; then
  log "ABORT: missing checkpoint $OUTRED/last.pth"
  mark "ABORT_MISSING_CKPT d2_redhf"
  exit 1
fi
for pair in "d7_hfsp:$OUTD7" "d8_fbrt:$OUTD8"; do
  name=${pair%%:*}; out=${pair#*:}
  if [ -f "$out/last.pth" ]; then
    log "ABORT: unexpected existing checkpoint $out/last.pth for fresh $name"
    mark "ABORT_EXISTING_CKPT $name"
    exit 1
  fi
done

log "GPU free before start: GPU0=$(gpu_free_mib "$GPU0")MiB GPU1=$(gpu_free_mib "$GPU1")MiB"
log "d2 last.pth: $(stat -c 'mtime=%y size=%s' "$OUTRED/last.pth")"

if ! wait_free "$GPU0" 30000 120; then mark "ABORT_GPU0_NOT_FREE"; log "ABORT GPU0 not free"; exit 1; fi
if ! wait_free "$GPU1" 30000 120; then mark "ABORT_GPU1_NOT_FREE"; log "ABORT GPU1 not free"; exit 1; fi

backup_logs d2_redhf "$OUTRED" || { mark "ABORT_BACKUP_LOG d2_redhf"; exit 1; }
backup_logs d7_hfsp "$OUTD7" || { mark "ABORT_BACKUP_LOG d7_hfsp"; exit 1; }
backup_logs d8_fbrt "$OUTD8" || { mark "ABORT_BACKUP_LOG d8_fbrt"; exit 1; }

# ---------------------------------------------------------------- d2 resume
log "Launching d2_redhf --resume auto on GPU0+GPU1 only"
run_ddp d2_redhf "$CFG_RED" 7792 "$OUTRED" --resume auto
RC_RED=$?
if [ "$RC_RED" -ne 0 ]; then
  log "D2 RESUME FAILED rc=$RC_RED; d7/d8 will not start"
  mark "D2_RESUME_FAILED rc=$RC_RED"
  exit "$RC_RED"
fi
mark "D2_RESUME_DONE $(date '+%F %T')"

# ---------------------------------------------------------------- d8/d7 fresh
if wait_free "$GPU0" 19000 300 && wait_free "$GPU1" 19000 300; then
  ( run_single d8_fbrt "$CFG_D8" "$GPU0" "$OUTD8" ) &
  P_D8=$!
  ( run_single d7_hfsp "$CFG_D7" "$GPU1" "$OUTD7" ) &
  P_D7=$!
  wait "$P_D8"; RC_D8=$?
  wait "$P_D7"; RC_D7=$?
  log "STAGE3_DONE d8_fbrt=$RC_D8 d7_hfsp=$RC_D7 $(date '+%F %T')"
  mark "STAGE3_DONE d8_fbrt=$RC_D8 d7_hfsp=$RC_D7"
else
  mark "STAGE3_SKIPPED GPU0_or_GPU1_not_free"
  log "STAGE3_SKIPPED GPU0 or GPU1 not free"
  exit 94
fi

if [ "$RC_D8" -eq 0 ] && [ "$RC_D7" -eq 0 ]; then
  mark "D2_RESUME_ALL_DONE $(date '+%F %T')"
  log "===== D2 RESUME ALL DONE $(date '+%F %T') ====="
  exit 0
fi
mark "D2_RESUME_PARTIAL d8_fbrt=$RC_D8 d7_hfsp=$RC_D7"
log "===== D2 RESUME PARTIAL d8_fbrt=$RC_D8 d7_hfsp=$RC_D7 ====="
exit 1
