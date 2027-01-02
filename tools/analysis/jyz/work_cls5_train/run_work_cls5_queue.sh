#!/usr/bin/env bash
# Sequential single-GPU work_cls5 queue bound to one GPU on one host.
# Usage: run_work_cls5_queue.sh <165|168> <worker_name> <GPU_UUID> <config> [config...]
# Waits until the GPU has NEED_FREE_MIB free before each job. On 168 GPU1
# (shared with the D7 DOTA run) set NEED_FREE_MIB=28000 so the queue waits
# until D7 exits and the card is empty.
set -uo pipefail

HOST="${1:?host required}"
WORKER="${2:?worker name required}"
GPU_UUID="${3:?GPU UUID required}"
shift 3
CONFIGS=("$@")

case "$HOST" in
  165) REPO="${WORK_CLS5_REPO:-/home/cx/cx_dir/projects/deimv2_daod}" ;;
  168) REPO="${WORK_CLS5_REPO:-/home/cx/cx_dir/projects/model_research/deimv2_daod}" ;;
  *) echo "unsupported host: $HOST" >&2; exit 2 ;;
esac
STATUS_DIR="$REPO/outputs/work_cls5_status"
mkdir -p "$STATUS_DIR" || exit 1
LOG="$STATUS_DIR/queue_${HOST}_${WORKER}.log"
NEED_FREE_MIB="${NEED_FREE_MIB:-12000}"
POLL_SECONDS="${POLL_SECONDS:-30}"

log() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }

free_mib() {
  nvidia-smi --query-gpu=uuid,memory.free --format=csv,noheader,nounits 2>/dev/null \
    | awk -F',' -v g="$GPU_UUID" '{gsub(/^ +| +$/,"",$1); gsub(/^ +| +$/,"",$2); if ($1==g) print $2}' | head -1
}

log "QUEUE_START host=$HOST worker=$WORKER gpu=$GPU_UUID need_free_mib=$NEED_FREE_MIB configs=${CONFIGS[*]}"
for name in "${CONFIGS[@]}"; do
  while true; do
    free="$(free_mib)"
    if [ -n "$free" ] && [ "$free" -ge "$NEED_FREE_MIB" ]; then
      log "QUEUE_LAUNCH name=$name free_mib=$free"
      break
    fi
    log "QUEUE_WAIT name=$name gpu=$GPU_UUID free_mib=${free:-unknown} need=$NEED_FREE_MIB"
    sleep "$POLL_SECONDS"
  done
  bash "$REPO/tools/analysis/jyz/work_cls5_train/run_work_cls5_job.sh" "$HOST" "$name" "$GPU_UUID"
  rc=$?
  log "QUEUE_JOB_END name=$name rc=$rc"
  sleep 10
done
log "QUEUE_DONE host=$HOST worker=$WORKER"
