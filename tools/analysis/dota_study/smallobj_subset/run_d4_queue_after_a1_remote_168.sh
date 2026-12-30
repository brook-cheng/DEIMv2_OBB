#!/usr/bin/env bash
# Queue D4 GaussianOBB recovery behind A1 output-level KD on 168.
#
# Why: on 2026-12-30 the user asked to stop D4 and prioritize A1 distillation.
# D4 was interrupted mid-run; this watcher waits until A1 has completed
# SUCCESSFULLY (A1_END rc=0 in A1 status.log), then waits for GPU2 free memory
# and resumes D4 from outputs/dota15_cls6_s_fz_d4_gauss_90ep/last.pth using
# `--resume auto` in the same output directory.  If A1 fails, the watcher
# blocks instead of starting D4, so D4 can never preempt A1.
#
# Usage on 168 (inside tmux):
#   bash tools/analysis/dota_study/smallobj_subset/run_d4_queue_after_a1_remote_168.sh
#
# Defaults: GPU2 (index 2, RTX 4090D 48GB), D4_NEED_FREE_MIB=19000,
#           D4_NEED_FREE_MIB can be overridden in the environment.
set -u

REPO=/home/cx/cx_dir/projects/model_research/deimv2_daod
# 168's conda root is /home/cx/miniconda3 (not the local WSL /home/cx/apps path).
CONDA=/home/cx/miniconda3/etc/profile.d/conda.sh
CFG_D4="./configs/custom_obb/dota15/s_fz_rep3_cls6_168_d4_gauss.yml"
A1_OUT="$REPO/outputs/dota15_cls6_s_fz_dA1_outkd_90ep"
D4_OUT="$REPO/outputs/dota15_cls6_s_fz_d4_gauss_90ep"
GPU_INDEX="${D4_QUEUE_GPU_INDEX:-2}"
NEED_FREE_MIB="${D4_NEED_FREE_MIB:-19000}"
A1_TRAIN_PAT='tools/train/train.py.*s_fz_rep3_cls6_168_dA1_outkd.yml'
A1_LAUNCH_PAT='run_dA1_outkd_remote_168.sh'
D4_TRAIN_PAT='tools/train/train.py.*s_fz_rep3_cls6_168_d4_gauss.yml'
A1_STATUS="$A1_OUT/status.log"
A1_TRAIN_LOG="$A1_OUT/train.log"
LOG="$D4_OUT/queue_after_a1.log"
STATUS="$D4_OUT/queue_status.log"

if [ -f "$CONDA" ]; then
  # shellcheck disable=SC1090
  source "$CONDA"
  conda activate deimv2
fi
export PATH="/home/cx/miniconda3/envs/deimv2/bin:$PATH"
cd "$REPO" || exit 1
mkdir -p "$D4_OUT" || exit 1

# One queue watcher per output directory.  Keep fd 9 open for the lifetime of
# this process; flock releases automatically if the watcher exits/dies.
exec 9>"$D4_OUT/.d4_queue_after_a1.lock"
if ! flock -n 9; then
  echo "$(date '+%F %T') ABORT: another D4-after-A1 queue watcher is already running" >&2
  exit 1
fi
exec >> "$LOG" 2>&1

log() { echo "$(date '+%F %T') $*"; }
mark() { echo "$(date '+%F %T') $*" >> "$STATUS"; }

gpu_free_mib() {
  nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits 2>/dev/null \
    | awk -F',' -v i="$GPU_INDEX" '{gsub(/ /,"",$1); gsub(/ /,"",$2); if ($1==i) print $2}' | head -1
}
gpu_uuid() {
  nvidia-smi --query-gpu=index,uuid --format=csv,noheader 2>/dev/null \
    | awk -F',' -v i="$GPU_INDEX" '{gsub(/ /,"",$1); gsub(/^ +| +$/,"",$2); if ($1==i) print $2}' | head -1
}

stamp() { date '+%Y%m%d_%H%M%S'; }

log "QUEUE_START repo=$REPO gpu=$GPU_INDEX need_free_mib=$NEED_FREE_MIB"
mark "QUEUE_START $(date '+%F %T') gpu=$GPU_INDEX need_free_mib=$NEED_FREE_MIB"

# Safety: never start a second D4 trainer from this watcher.
if pgrep -af "$D4_TRAIN_PAT" >/dev/null; then
  log "BLOCKED: a D4 training process is already running:"
  pgrep -af "$D4_TRAIN_PAT" || true
  mark "BLOCKED_D4_ALREADY_RUNNING $(date '+%F %T')"
  exit 2
fi

# Wait for A1's launcher to record successful completion.  Failure markers are
# terminal: leave D4 paused and tell the operator to fix A1 first.
last_note=0
missing_a1=0
while :; do
  if [ -f "$A1_STATUS" ]; then
    if grep -q 'A1_END rc=0 ' "$A1_STATUS"; then
      log "A1 completed successfully (A1_END rc=0); D4 is now eligible to resume"
      mark "A1_DONE_OBSERVED $(date '+%F %T')"
      break
    fi
    if grep -qE 'PREFLIGHT_FAILED|ABORT_|A1_END rc=[1-9]' "$A1_STATUS"; then
      log "BLOCKED: A1 did not complete successfully; D4 stays paused:"
      grep -E 'PREFLIGHT_FAILED|ABORT_|A1_END rc=' "$A1_STATUS" | tail -n 5 || true
      mark "BLOCKED_A1_FAILED $(date '+%F %T')"
      exit 2
    fi
  fi

  now=$(date +%s)
  if [ $((now - last_note)) -ge 1800 ]; then
    last_note=$now
    a1_tail="$(tail -n 1 "$A1_TRAIN_LOG" 2>/dev/null | tr '\n' ' ' | cut -c1-180)"
    log "waiting for A1 completion; A1 status=$(grep -E 'A1_START|A1_END|PREFLIGHT_FAILED|ABORT_' "$A1_STATUS" 2>/dev/null | tail -n 1 | tr '\n' ' '); A1 log tail: $a1_tail"
  fi

  # Defensive liveness: if neither the A1 trainer nor its launcher exists and
  # no success marker arrived, block after 10 minutes instead of spinning.
  if ! pgrep -f "$A1_TRAIN_PAT" >/dev/null && ! pgrep -f "$A1_LAUNCH_PAT" >/dev/null; then
    missing_a1=$((missing_a1 + 1))
    if [ "$missing_a1" -ge 10 ]; then
      log "BLOCKED: no A1 trainer/launcher and no A1_END rc=0 marker after $missing_a1 checks; D4 stays paused"
      mark "BLOCKED_A1_LIVENESS $(date '+%F %T')"
      exit 2
    fi
  else
    missing_a1=0
  fi
  sleep 30
done

# A1 exited successfully; make sure no A1 trainer remains and no D4 trainer was
# started concurrently before we invest in waiting for GPU memory.
while pgrep -f "$A1_TRAIN_PAT" >/dev/null; do sleep 5; done
if pgrep -af "$D4_TRAIN_PAT" >/dev/null; then
  log "BLOCKED: D4 is already running when A1 finished:"
  pgrep -af "$D4_TRAIN_PAT" || true
  mark "BLOCKED_D4_ALREADY_RUNNING $(date '+%F %T')"
  exit 2
fi
if [ ! -s "$D4_OUT/last.pth" ]; then
  log "BLOCKED: D4 resume checkpoint $D4_OUT/last.pth is missing or empty"
  mark "BLOCKED_D4_NO_CHECKPOINT $(date '+%F %T')"
  exit 2
fi

# Wait for GPU2 to have enough free memory in 3 consecutive samples so an
# epoch-boundary dip from another process cannot trigger a false start.
last_free_note=0
while :; do
  stable=1
  free_now=0
  for sample in 1 2 3; do
    free_now="$(gpu_free_mib)"
    if [ -z "$free_now" ] || [ "$free_now" -lt "$NEED_FREE_MIB" ]; then
      stable=0
      break
    fi
    [ "$sample" -lt 3 ] && sleep 3
  done
  if [ "$stable" -eq 1 ]; then
    log "GPU$GPU_INDEX free memory stable >= ${NEED_FREE_MIB}MiB (last sample=${free_now}MiB)"
    break
  fi
  now=$(date +%s)
  if [ $((now - last_free_note)) -ge 300 ]; then
    last_free_note=$now
    log "waiting for GPU$GPU_INDEX free memory >= ${NEED_FREE_MIB}MiB (current=${free_now:-unknown}MiB)"
  fi
  sleep 30
done

GPU_UUID="$(gpu_uuid)"
if [ -z "$GPU_UUID" ]; then
  log "BLOCKED: GPU index $GPU_INDEX not found"
  mark "BLOCKED_GPU_NOT_FOUND $(date '+%F %T')"
  exit 2
fi

# Preserve the previous D4 training log before --resume auto opens a new one.
STAMP="$(stamp)"
if [ -f "$D4_OUT/train.log" ]; then
  cp -p "$D4_OUT/train.log" "$D4_OUT/train.before_queue_resume_${STAMP}.log" || {
    log "BLOCKED: failed to archive $D4_OUT/train.log"
    mark "BLOCKED_LOG_BACKUP $(date '+%F %T')"
    exit 2
  }
fi

# Keep D4's original logging behavior (local file only; no Comet for this run).
unset COMET_API_KEY
export PYTHONUNBUFFERED=1
log "D4_RESUME_START gpu=$GPU_INDEX uuid=$GPU_UUID free_mib=$free_now out=$D4_OUT cfg=$CFG_D4 resume=auto"
mark "D4_RESUME_START $(date '+%F %T') gpu=$GPU_INDEX"
CUDA_VISIBLE_DEVICES="$GPU_UUID" python -u tools/train/train.py \
  -c "$CFG_D4" --device cuda:0 --seed=0 --output-dir "$D4_OUT" \
  --resume auto 2>&1 | tee "$D4_OUT/train.log" >/dev/null
rc=${PIPESTATUS[0]}
echo "TRAIN_EXIT=$rc $(date '+%F %T')" >> "$D4_OUT/train.log"
log "D4_RESUME_END rc=$rc $(date '+%F %T')"
mark "D4_END rc=$rc $(date '+%F %T')"
exit "$rc"
