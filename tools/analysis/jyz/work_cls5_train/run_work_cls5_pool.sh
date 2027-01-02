#!/usr/bin/env bash
# Concurrent work_cls5 pool bound to one GPU on one host.
#
# Unlike run_work_cls5_queue.sh (one job at a time, wait for the whole GPU to
# become free), this pool keeps up to MAX_TOTAL work_cls5 training processes on
# the GPU and refills a slot as soon as any job finishes.  It counts active
# run_work_cls5_job.sh processes bound to the given GPU UUID, including jobs
# started by another queue/pool, so existing jobs are preserved and never
# duplicated.  Pending configs are launched in the given order whenever
#   active_jobs_on_gpu < MAX_TOTAL and free_mib >= NEED_FREE_MIB.
#
# Usage:
#   run_work_cls5_pool.sh <165|168> <worker> <GPU_UUID> <max_total> <need_free_mib> <config> [config...]
set -uo pipefail

HOST="${1:?host required}"
WORKER="${2:?worker_name required}"
GPU_UUID="${3:?GPU UUID required}"
MAX_TOTAL="${4:?max_total required}"
NEED_FREE_MIB="${5:?need_free_mib required}"
shift 5
CONFIGS=("$@")

if ! [[ "$MAX_TOTAL" =~ ^[1-9][0-9]*$ ]]; then
  echo "ABORT: max_total must be a positive integer" >&2
  exit 2
fi
if ! [[ "$NEED_FREE_MIB" =~ ^[0-9]+$ ]]; then
  echo "ABORT: need_free_mib must be a non-negative integer" >&2
  exit 2
fi
if [ "${#CONFIGS[@]}" -eq 0 ]; then
  echo "ABORT: at least one config is required" >&2
  exit 2
fi

case "$HOST" in
  165) REPO="${WORK_CLS5_REPO:-/home/cx/cx_dir/projects/deimv2_daod}" ;;
  168) REPO="${WORK_CLS5_REPO:-/home/cx/cx_dir/projects/model_research/deimv2_daod}" ;;
  *) echo "unsupported host: $HOST" >&2; exit 2 ;;
esac

STATUS_DIR="$REPO/outputs/work_cls5_status"
LOG="$STATUS_DIR/pool_${HOST}_${WORKER}.log"
JOB="$REPO/tools/analysis/jyz/work_cls5_train/run_work_cls5_job.sh"
POLL_SECONDS="${POLL_SECONDS:-30}"
mkdir -p "$STATUS_DIR" || exit 1

log() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }

free_mib() {
  nvidia-smi --query-gpu=uuid,memory.free --format=csv,noheader,nounits 2>/dev/null \
    | awk -F',' -v g="$GPU_UUID" '{gsub(/^ +| +$/,"",$1); gsub(/^ +| +$/,"",$2); if ($1==g) print $2}' | head -1
}

# Count only the job wrapper processes (one per active work_cls5 job), not the
# training process and its dataloader workers, which share a command line.
active_jobs_on_gpu() {
  # Match only the actual wrapper invocation
  #   bash .../run_work_cls5_job.sh <host> <name> <uuid>
  # and ignore a parent `bash -c ...` launcher that mentions the same command.
  ps -eo pid=,args= | awk -v h="$HOST" -v g="$GPU_UUID" '
    $2 == "bash" && $3 ~ /run_work_cls5_job\\.sh$/ && $4 == h && $6 == g { count++ }
    END { print count + 0 }
  '
}

log "POOL_START host=$HOST worker=$WORKER gpu=$GPU_UUID max_total=$MAX_TOTAL need_free_mib=$NEED_FREE_MIB configs=${CONFIGS[*]}"

# Pre-claim every config in this pool before launching anything.  This closes
# the race with the older sequential queues: their future job.sh calls carry
# no WORK_CLS5_POOL_TOKEN and will skip claimed configs instead of starting a
# duplicate.  A claim owned by another worker is a hard error.
for name in "${CONFIGS[@]}"; do
  claim="$STATUS_DIR/${name}.claim"
  if [ -f "$claim" ]; then
    existing="$(head -1 "$claim" 2>/dev/null || true)"
    if [ "$existing" != "$WORKER" ]; then
      log "ABORT_CLAIM_CONFLICT name=$name existing=$existing worker=$WORKER"
      exit 1
    fi
  fi
done
for name in "${CONFIGS[@]}"; do
  printf '%s\n' "$WORKER" > "$STATUS_DIR/${name}.claim" || {
    log "ABORT_CLAIM_WRITE name=$name"
    exit 1
  }
  log "POOL_CLAIM name=$name worker=$WORKER"
done

for name in "${CONFIGS[@]}"; do
  if pgrep -af "tools/train/train.py.*work_cls5_runtime_configs/${HOST}/wcls5_${name}\\.yml" >/dev/null 2>&1; then
    log "POOL_SKIP_ALREADY_RUNNING name=$name"
    continue
  fi
  while true; do
    active="$(active_jobs_on_gpu)"
    free="$(free_mib)"
    if [ -n "${free:-}" ] && [ "$active" -lt "$MAX_TOTAL" ] && [ "$free" -ge "$NEED_FREE_MIB" ]; then
      log "POOL_LAUNCH name=$name active=$active free_mib=$free max_total=$MAX_TOTAL"
      WORK_CLS5_POOL_TOKEN="$WORKER" bash "$JOB" "$HOST" "$name" "$GPU_UUID" >> "$LOG" 2>&1 &
      # Give job.sh a moment to register in the process table before counting
      # slots for the next config.
      sleep 5
      break
    fi
    log "POOL_WAIT name=$name active=$active free_mib=${free:-unknown} max_total=$MAX_TOTAL need=$NEED_FREE_MIB"
    sleep "$POLL_SECONDS"
  done
done

wait
log "POOL_DONE host=$HOST worker=$WORKER"
