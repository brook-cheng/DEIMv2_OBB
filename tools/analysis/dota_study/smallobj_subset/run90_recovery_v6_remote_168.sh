#!/usr/bin/env bash
# 2026-12-29 recovery dispatcher for the 90-epoch DOTA study on 168.
#
# Restores the interrupted jobs using the pre-interruption GPU layout:
#   - GPU2 chain: D5 (resume epoch 53) -> D4 (fresh) -> D6 (fresh)
#   - GPU1: qrefiner (resume last epoch) sharing GPU1 with d1_sch2 rank 1
#   - GPU0+GPU1: d1_sch2 2-rank DDP + SyncBN (resume epoch 86)
#   - after d1_sch2 and qrefiner succeed: redhf 2-rank DDP (fresh) on GPU0+GPU1,
#     then d8 on GPU0 and d7 on GPU1 in parallel.
# d1_sch1 stays on the personal 4080S and is NOT started here.
# baseline and tinyformer already completed 90/90 and are NOT rerun.
#
# This script never writes to checkpoint files; old logs are copied aside before
# new train.log output is opened. It is intentionally a one-shot dispatcher.

REPO=/home/cx/cx_dir/projects/model_research/deimv2_daod
STATE_DIR="$REPO/outputs/dota15_cls6_s_fz_recovery_20261229"
LOG="$STATE_DIR/dispatch.log"
STATUS="$STATE_DIR/status.log"
STAMP="$(date '+%Y%m%d_%H%M')"

cd "$REPO" || exit 1
mkdir -p "$STATE_DIR" || exit 1
# Keep a copy of the exact dispatcher next to the state logs (survives /tmp cleanup).
cp -p "$0" "$STATE_DIR/run90_recovery_v6_remote_168.sh" 2>/dev/null || true
exec >> "$LOG" 2>&1
: > "$STATUS"

log() { echo "$(date '+%F %T') $*"; }
mark() { echo "$(date '+%F %T') $*" >> "$STATUS"; }

if tmux has-session -t run90_dispatch 2>/dev/null || tmux has-session -t run_d4d8_dispatch 2>/dev/null; then
  log "ABORT: an old dispatch tmux session still exists"
  mark "ABORT_OLD_SESSION_EXISTS"
  exit 1
fi

source /home/cx/miniconda3/etc/profile.d/conda.sh
conda activate deimv2 || { log "ABORT: conda activate deimv2 failed"; mark "ABORT_CONDA"; exit 1; }
export PYTHONUNBUFFERED=1
# The pre-interruption non-interactive runs did not have COMET_API_KEY exported;
# keep that behavior so the resumed runs match them (and do not suddenly start logging to Comet).
unset COMET_API_KEY

GPU0=GPU-46e7fddf-01e8-8cf4-e1cc-4d1ca473274a
GPU1=GPU-d72ff2a7-3e9a-f8c7-7cd3-e54aee88d564
GPU2=GPU-3f1cb04c-7a4b-8fdc-f31f-8f22da34a075

CFG_DIR=./configs/custom_obb/dota15
CFG_S2="$CFG_DIR/s_fz_rep3_cls6_168_d1_sch2.yml"
CFG_Q="$CFG_DIR/s_fz_rep3_cls6_168_d3_qrefiner.yml"
CFG_D5="$CFG_DIR/s_fz_rep3_cls6_168_d5_dpgs.yml"
CFG_D4="$CFG_DIR/s_fz_rep3_cls6_168_d4_gauss.yml"
CFG_D6="$CFG_DIR/s_fz_rep3_cls6_168_d6_tasi.yml"
CFG_RED="$CFG_DIR/s_fz_rep3_cls6_168_d2_redhf.yml"
CFG_D7="$CFG_DIR/s_fz_rep3_cls6_168_d7_hfsp.yml"
CFG_D8="$CFG_DIR/s_fz_rep3_cls6_168_d8_fbrt.yml"

OUTS2="$REPO/outputs/dota15_cls6_s_fz_d1_sch2_90ep"
OUTQ="$REPO/outputs/dota15_cls6_s_fz_d3_qrefiner_90ep"
OUTD5="$REPO/outputs/dota15_cls6_s_fz_d5_dpgs_90ep"
OUTD4="$REPO/outputs/dota15_cls6_s_fz_d4_gauss_90ep"
OUTD6="$REPO/outputs/dota15_cls6_s_fz_d6_tasi_90ep"
OUTRED="$REPO/outputs/dota15_cls6_s_fz_d2_redhf_90ep"
OUTD7="$REPO/outputs/dota15_cls6_s_fz_d7_hfsp_90ep"
OUTD8="$REPO/outputs/dota15_cls6_s_fz_d8_fbrt_90ep"

# ---------------------------------------------------------------- helpers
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

backup_resume_logs() {
  local name="$1" out="$2"
  if [ -f "$out/train.log" ]; then
    cp -p "$out/train.log" "$out/train.before_recovery_${STAMP}.log" || return 1
  fi
  if [ -f "$out/log.txt" ]; then
    cp -p "$out/log.txt" "$out/log.before_recovery_${STAMP}.txt" || return 1
  fi
  log "[$name] old logs archived with stamp $STAMP"
  return 0
}

backup_failed_logs() {
  local name="$1" out="$2"
  if [ -f "$out/train.log" ]; then
    cp -p "$out/train.log" "$out/train.failed_before_restart_${STAMP}.log" || return 1
  fi
  log "[$name] old failed log archived with stamp $STAMP"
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

worker_gpu2() {
  local rc
  if ! wait_free "$GPU2" 18000 900; then
    mark "GPU2_CHAIN_STOP wait_before_D5_timeout"
    return 94
  fi
  run_single d5_dpgs "$CFG_D5" "$GPU2" "$OUTD5" --resume auto; rc=$?
  if [ "$rc" -ne 0 ]; then mark "GPU2_CHAIN_STOP D5 rc=$rc"; return "$rc"; fi
  if ! wait_free "$GPU2" 18000 300; then
    mark "GPU2_CHAIN_STOP wait_before_D4_timeout"
    return 94
  fi
  run_single d4_gauss "$CFG_D4" "$GPU2" "$OUTD4"; rc=$?
  if [ "$rc" -ne 0 ]; then mark "GPU2_CHAIN_STOP D4 rc=$rc"; return "$rc"; fi
  if ! wait_free "$GPU2" 18000 300; then
    mark "GPU2_CHAIN_STOP wait_before_D6_timeout"
    return 94
  fi
  run_single d6_tasi "$CFG_D6" "$GPU2" "$OUTD6"; rc=$?
  if [ "$rc" -ne 0 ]; then mark "GPU2_CHAIN_STOP D6 rc=$rc"; fi
  return "$rc"
}

# ---------------------------------------------------------------- preflight
mark "RECOVERY_START $(date '+%F %T')"
log "===== RECOVERY START $(date '+%F %T') stamp=$STAMP ====="
for cfg in "$CFG_S2" "$CFG_Q" "$CFG_D5" "$CFG_D4" "$CFG_D6" "$CFG_RED" "$CFG_D7" "$CFG_D8"; do
  if [ ! -f "$cfg" ]; then
    log "ABORT: missing config $cfg"
    mark "ABORT_MISSING_CONFIG $cfg"
    exit 1
  fi
done
for pair in "d1_sch2:$OUTS2" "qrefiner:$OUTQ" "d5_dpgs:$OUTD5"; do
  name=${pair%%:*}; out=${pair#*:}
  if [ ! -f "$out/last.pth" ]; then
    log "ABORT: missing checkpoint $out/last.pth for $name"
    mark "ABORT_MISSING_CKPT $name $out"
    exit 1
  fi
done

log "GPU free before start: GPU0=$(gpu_free_mib "$GPU0")MiB GPU1=$(gpu_free_mib "$GPU1")MiB GPU2=$(gpu_free_mib "$GPU2")MiB"
# GPU0 and GPU1 were idle with ~32GiB free after reboot; qrefiner+d1_sch2 shared GPU1
# before the crash, so only proceed if the cards are actually free enough now.
if ! wait_free "$GPU0" 28000 120; then mark "ABORT_GPU0_NOT_FREE"; log "ABORT GPU0 not free"; exit 1; fi
if ! wait_free "$GPU1" 31000 120; then mark "ABORT_GPU1_NOT_FREE"; log "ABORT GPU1 not free"; exit 1; fi

backup_resume_logs d1_sch2 "$OUTS2" || { mark "ABORT_BACKUP_LOG d1_sch2"; exit 1; }
backup_resume_logs qrefiner "$OUTQ" || { mark "ABORT_BACKUP_LOG qrefiner"; exit 1; }
backup_resume_logs d5_dpgs "$OUTD5" || { mark "ABORT_BACKUP_LOG d5_dpgs"; exit 1; }
backup_failed_logs d2_redhf "$OUTRED" || { mark "ABORT_BACKUP_LOG d2_redhf"; exit 1; }
backup_failed_logs d7_hfsp "$OUTD7" || { mark "ABORT_BACKUP_LOG d7_hfsp"; exit 1; }
backup_failed_logs d8_fbrt "$OUTD8" || { mark "ABORT_BACKUP_LOG d8_fbrt"; exit 1; }

# ---------------------------------------------------------------- GPU2 chain
( worker_gpu2 ) &
P_GPU2=$!
log "PID P_GPU2=$P_GPU2"

# ---------------------------------------------------------------- stage 1: GPU1 shared
# Match pre-interruption layout: qrefiner on GPU1, d1_sch2 DDP on GPU0+GPU1.
( run_single d3_qrefiner "$CFG_Q" "$GPU1" "$OUTQ" --resume auto ) &
P_Q=$!
sleep 3
( run_ddp d1_sch2 "$CFG_S2" 7791 "$OUTS2" --resume auto -u sync_bn=true ) &
P_S2=$!
log "PIDS P_GPU2=$P_GPU2 P_Q=$P_Q P_S2=$P_S2"

wait "$P_Q"; RC_Q=$?
wait "$P_S2"; RC_S2=$?
log "STAGE1_DONE d1_sch2=$RC_S2 qrefiner=$RC_Q $(date '+%F %T')"
mark "STAGE1_DONE d1_sch2=$RC_S2 qrefiner=$RC_Q"

RC_RED=SKIPPED
RC_D8=SKIPPED
RC_D7=SKIPPED
if [ "$RC_S2" -eq 0 ] && [ "$RC_Q" -eq 0 ]; then
  if wait_free "$GPU0" 19000 300 && wait_free "$GPU1" 19000 300; then
    ( run_ddp d2_redhf "$CFG_RED" 7790 "$OUTRED" ) &
    P_RED=$!
    wait "$P_RED"; RC_RED=$?
    log "STAGE2_DONE d2_redhf=$RC_RED $(date '+%F %T')"
    mark "STAGE2_DONE d2_redhf=$RC_RED"
    if [ "$RC_RED" -eq 0 ]; then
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
      fi
    else
      mark "STAGE3_SKIPPED d2_redhf_failed"
    fi
  else
    mark "STAGE2_SKIPPED GPU0_or_GPU1_not_free"
  fi
else
  mark "STAGE2_SKIPPED stage1_failed"
fi

wait "$P_GPU2"; RC_GPU2=$?
log "GPU2_CHAIN_DONE rc=$RC_GPU2 $(date '+%F %T')"
mark "RECOVERY_DONE $(date '+%F %T') stage1_d1_sch2=$RC_S2 stage1_qrefiner=$RC_Q stage2_redhf=$RC_RED stage3_d8=$RC_D8 stage3_d7=$RC_D7 gpu2_chain=$RC_GPU2"
log "===== RECOVERY DONE $(date '+%F %T') ====="

if [ "$RC_S2" -eq 0 ] && [ "$RC_Q" -eq 0 ] && [ "$RC_RED" = "0" ] && [ "$RC_D8" = "0" ] && [ "$RC_D7" = "0" ] && [ "$RC_GPU2" -eq 0 ]; then
  exit 0
fi
exit 1
