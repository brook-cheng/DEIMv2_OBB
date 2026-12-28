#!/bin/bash
# 168-side v5 dispatcher: use the idle GPU2 (4090D, 25.2GiB free) right away.
#
# Plan (2026-12-28 15:05, user-approved "use GPU2 today"):
#   - GPU2: D5 DPGS -> D4 Gauss -> D6 TASI (one single-GPU bs6 job at a time)
#   - GPU0+GPU1: d2_redhf 90ep DDP (bs3/rank, total bs6) after the old v3
#     stage-A jobs finish and the v3 dispatcher has exited
#   - GPU0/GPU1 after redhf: D8 FBRT and D7 HFSP in parallel
#
# The old v4 watcher is SIGKILLed by the launcher (it has no training children)
# so that its d1_sch1 hold file stays in place and it cannot start D5 on GPU0.
# The running v3 parent is kept alive: its training children (tiny, qrefiner,
# d1_sch2) share the tmux pane's process group and must not be interrupted.
#
# v3 still tries to launch d1_sch1 and d2_redhf on its own after stage A.
# Both configs are deliberately held aside so those launches fail immediately:
#   /tmp/d1_sch1_skip_hold.yml   (already held by v4, kept by us)
#   /tmp/d2_redhf_skip_hold.yml  (held here before v3 can reach stage B)
# v5 waits for v3 to finish (ALL_90EP_V3_DONE), archives the two failed attempt
# directories, restores both configs, and only then launches the real redhf.
#
# We do NOT trap EXIT to restore configs: before v3 is done they must stay held.
set -u

REPO=/home/cx/cx_dir/projects/model_research/deimv2_daod
V3_LOG=/tmp/run90_dispatch.log
LOG=/tmp/run_d4d8_v5.log
FAILFILE=/tmp/run_d4d8_v5.failures
DONEFILE=/tmp/run_d4d8_v5.done
STATUS=/tmp/run_d4d8_v5_status.log

HOLD_S1=/tmp/d1_sch1_skip_hold.yml
HOLD_RED=/tmp/d2_redhf_skip_hold.yml
CFG_S1="$REPO/configs/custom_obb/dota15/s_fz_rep3_cls6_168_d1_sch1.yml"
CFG_RED="$REPO/configs/custom_obb/dota15/s_fz_rep3_cls6_168_d2_redhf.yml"

GPU0=GPU-46e7fddf-01e8-8cf4-e1cc-4d1ca473274a
GPU1=GPU-d72ff2a7-3e9a-f8c7-7cd3-e54aee88d564
GPU2=GPU-3f1cb04c-7a4b-8fdc-f31f-8f22da34a075

OUTRED="$REPO/outputs/dota15_cls6_s_fz_d2_redhf_90ep"
OUTS1="$REPO/outputs/dota15_cls6_s_fz_d1_sch1_90ep"
OUTS2="$REPO/outputs/dota15_cls6_s_fz_d1_sch2_90ep"
OUTTINY="$REPO/outputs/dota15_cls6_s_fz_d2_tinyformer_90ep"
OUTQ="$REPO/outputs/dota15_cls6_s_fz_d3_qrefiner_90ep"
OUTBASE="$REPO/outputs/dota15_cls6_s_fz_90ep"
OUTD5="$REPO/outputs/dota15_cls6_s_fz_d5_dpgs_90ep"
OUTD4="$REPO/outputs/dota15_cls6_s_fz_d4_gauss_90ep"
OUTD6="$REPO/outputs/dota15_cls6_s_fz_d6_tasi_90ep"
OUTD8="$REPO/outputs/dota15_cls6_s_fz_d8_fbrt_90ep"
OUTD7="$REPO/outputs/dota15_cls6_s_fz_d7_hfsp_90ep"

source /home/cx/miniconda3/etc/profile.d/conda.sh
conda activate deimv2
export PYTHONUNBUFFERED=1
cd "$REPO" || exit 1

exec >> "$LOG" 2>&1
: > "$STATUS"
: > "$FAILFILE"
mark() { echo "$(date '+%F %T') $*" >> "$STATUS"; }
fail() { echo "$(date '+%F %T') $*" >> "$FAILFILE"; }
log() { echo "$(date '+%F %T') $*"; }

if tmux has-session -t run_d4d8_dispatch 2>/dev/null; then
  echo "ABORT: old v4 tmux session still exists; refusing to start"
  mark "ABORT_OLD_V4_PRESENT"
  echo "1" > "$DONEFILE"
  exit 1
fi
V3_PID=$(tmux list-panes -t run90_dispatch -F '#{pane_pid}' 2>/dev/null | head -1)
if [ -z "$V3_PID" ]; then
  echo "ABORT: run90_dispatch pane not found"
  mark "ABORT_NO_V3"
  echo "1" > "$DONEFILE"
  exit 1
fi
echo "=== D4D8 V5 START $(date) v3_pid=$V3_PID ==="
mark "V5_START"

# ---------------------------------------------------------------- hold configs
if [ -e "$CFG_S1" ]; then
  if [ -e "$HOLD_S1" ]; then
    echo "ABORT: d1_sch1 cfg and hold both exist"
    mark "ABORT_S1_HOLD_CONFLICT"
    echo "1" > "$DONEFILE"
    exit 1
  fi
  mv "$CFG_S1" "$HOLD_S1" || { echo "ABORT: cannot hold s1 cfg"; mark "ABORT_S1_HOLD"; echo "1" > "$DONEFILE"; exit 1; }
  echo "D1_SCH1_CONFIG_HELD_BY_V5"
  mark "D1_SCH1_HELD"
elif [ -f "$HOLD_S1" ]; then
  echo "D1_SCH1_CONFIG_ALREADY_HELD"
else
  echo "ABORT: d1_sch1 cfg missing and hold missing"
  mark "ABORT_S1_MISSING"
  echo "1" > "$DONEFILE"
  exit 1
fi

if [ -e "$CFG_RED" ]; then
  if [ -e "$HOLD_RED" ]; then
    echo "ABORT: redhf cfg and hold both exist"
    mark "ABORT_RED_HOLD_CONFLICT"
    echo "1" > "$DONEFILE"
    exit 1
  fi
  mv "$CFG_RED" "$HOLD_RED" || { echo "ABORT: cannot hold redhf cfg"; mark "ABORT_RED_HOLD"; echo "1" > "$DONEFILE"; exit 1; }
  echo "D2_REDHF_CONFIG_HELD_BY_V5 $(date)"
  mark "D2_REDHF_HELD"
elif [ -f "$HOLD_RED" ]; then
  echo "D2_REDHF_CONFIG_ALREADY_HELD"
else
  echo "ABORT: redhf cfg missing and hold missing"
  mark "ABORT_RED_MISSING"
  echo "1" > "$DONEFILE"
  exit 1
fi

export COMET_API_KEY="$(bash -ic 'printf %s "$COMET_API_KEY"' 2>/dev/null)"
echo "COMET_KEY_LEN=${#COMET_API_KEY}"

# ---------------------------------------------------------------- GPU helpers
gpu_used_mib() {
  local gpu="$1"
  nvidia-smi --query-compute-apps=gpu_uuid,used_memory --format=csv,noheader,nounits 2>/dev/null \
    | awk -F',' -v g="$gpu" '{gsub(/ /,"",$1); gsub(/ /,"",$2); if ($1==g) s+=$2} END {printf "%d\n", s+0}'
}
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
      echo "GPU_FREE_OK gpu=$gpu free_mib=${free} need_mib=$need $(date)"
      return 0
    fi
    now=$(date +%s)
    if [ $((now - start)) -ge "$timeout" ]; then
      echo "GPU_FREE_TIMEOUT gpu=$gpu free_mib=${free:-unknown} need_mib=$need $(date)"
      return 1
    fi
    echo "WAIT_GPU_FREE gpu=$gpu free_mib=${free:-unknown} need_mib=$need $(date)"
    sleep 20
  done
}
wait_used_below() {
  local gpu="$1" limit="$2" timeout="$3"
  local start now used
  start=$(date +%s)
  while true; do
    used=$(gpu_used_mib "$gpu")
    if [ "${used:-0}" -lt "$limit" ]; then
      echo "GPU_USED_OK gpu=$gpu used_mib=${used} limit_mib=$limit $(date)"
      return 0
    fi
    now=$(date +%s)
    if [ $((now - start)) -ge "$timeout" ]; then
      echo "GPU_USED_TIMEOUT gpu=$gpu used_mib=${used:-unknown} limit_mib=$limit $(date)"
      return 1
    fi
    echo "WAIT_GPU_USED gpu=$gpu used_mib=${used:-unknown} limit_mib=$limit $(date)"
    sleep 15
  done
}

run_job() {
  local name="$1" cfg="$2" gpu="$3" out="$4"
  if [ -e "$out" ]; then
    echo "[$name] REFUSE_OUTPUT_EXISTS $out $(date)"
    fail "$name rc=99 output_exists $out"
    return 99
  fi
  mkdir -p "$out"
  echo "[$name] START $(date) gpu=$gpu cfg=$cfg out=$out"
  mark "$name START"
  CUDA_VISIBLE_DEVICES="$gpu" python -u tools/train/train.py -c "$cfg" --device cuda:0 --seed=0 --output-dir "$out" 2>&1 | tee "$out/train.log"
  local rc=${PIPESTATUS[0]}
  echo "TRAIN_EXIT=$rc $(date)" | tee -a "$out/train.log"
  echo "[$name] END rc=$rc $(date)"
  if [ "$rc" -ne 0 ]; then
    fail "$name rc=$rc $(date)"
  fi
  mark "$name END rc=$rc"
  return "$rc"
}

# ---------------------------------------------------------------- GPU2 chain
worker_gpu2() {
  if ! wait_free "$GPU2" 18000 900; then
    fail "gpu2_chain rc=94 GPU2 had <18GiB free before D5"
    return 94
  fi
  echo "=== D5_START $(date) ==="
  mark "D5_START"
  run_job d5_dpgs ./configs/custom_obb/dota15/s_fz_rep3_cls6_168_d5_dpgs.yml "$GPU2" "$OUTD5" || true
  if wait_free "$GPU2" 18000 300; then
    echo "=== D4_START $(date) ==="
    mark "D4_START"
    run_job d4_gauss ./configs/custom_obb/dota15/s_fz_rep3_cls6_168_d4_gauss.yml "$GPU2" "$OUTD4" || true
  else
    fail "d4_gauss rc=94 GPU2 had <18GiB free after D5"
  fi
  if wait_free "$GPU2" 18000 300; then
    echo "=== D6_START $(date) ==="
    mark "D6_START"
    run_job d6_tasi ./configs/custom_obb/dota15/s_fz_rep3_cls6_168_d6_tasi.yml "$GPU2" "$OUTD6" || true
  else
    fail "d6_tasi rc=94 GPU2 had <18GiB free after D4"
  fi
  echo "=== GPU2_CHAIN_DONE $(date) ==="
  mark "GPU2_CHAIN_DONE"
}

worker_gpu2 &
P_GPU2=$!
echo "PID_GPU2_CHAIN D5+D4+D6=$P_GPU2"

# ---------------------------------------------------------------- wait old v3
echo "WAIT_V3_ALL_90EP_DONE $(date)"
mark "WAIT_V3_DONE"
while true; do
  if grep -aq "ALL_90EP_V3_DONE" "$V3_LOG" 2>/dev/null; then
    echo "V3_DONE_MARKER_SEEN $(date)"
    break
  fi
  if ! kill -0 "$V3_PID" 2>/dev/null; then
    sleep 3
    if grep -aq "ALL_90EP_V3_DONE" "$V3_LOG" 2>/dev/null; then
      break
    fi
    echo "ABORT_WAIT: v3 exited without ALL_90EP_V3_DONE $(date)"
    mark "ABORT_NO_V3_DONE"
    fail "v3_dispatcher rc=91 exited without ALL_90EP_V3_DONE"
    echo "1" > "$DONEFILE"
    exit 1
  fi
  sleep 20
done
for _ in 1 2 3 4 5; do
  kill -0 "$V3_PID" 2>/dev/null || break
  sleep 1
done
echo "V3_PROCESS_GONE $(date)"
mark "V3_DONE"

# Log the old stage-A exit codes (normal path: all zero).
for pair in "tiny:$OUTTINY" "qrefiner:$OUTQ" "baseline:$OUTBASE" "d1_sch2:$OUTS2"; do
  name=${pair%%:*}
  dir=${pair#*:}
  if grep -aq "TRAIN_EXIT=0" "$dir/train.log" 2>/dev/null; then
    echo "OLD_STAGE_OK $name rc=0"
  else
    last=$(grep -ao "TRAIN_EXIT=[0-9]*" "$dir/train.log" 2>/dev/null | tail -1)
    echo "OLD_STAGE_BAD $name ${last:-missing_exit_marker}"
    fail "old_stage_$name ${last:-missing_exit_marker}"
  fi
done

# Archive failed skip attempts from v3, then restore both held configs.
sleep 3
if [ -d "$OUTRED" ]; then
  SKIP_RED="/tmp/dota15_cls6_s_fz_d2_redhf_90ep_skipped_attempt_$(date +%Y%m%d_%H%M%S)"
  if mv "$OUTRED" "$SKIP_RED"; then
    echo "D2_REDHF_SKIPPED_DIR_ARCHIVED=$SKIP_RED $(date)"
  else
    echo "ERROR: could not archive skipped redhf dir $OUTRED"
    fail "redhf rc=92 could_not_archive_skipped_dir"
  fi
fi
if [ -d "$OUTS1" ]; then
  SKIP_S1="/tmp/dota15_cls6_s_fz_d1_sch1_90ep_skipped_attempt_$(date +%Y%m%d_%H%M%S)"
  if mv "$OUTS1" "$SKIP_S1"; then
    echo "D1_SCH1_SKIPPED_DIR_ARCHIVED=$SKIP_S1 $(date)"
  else
    echo "WARN: could not archive skipped d1_sch1 dir $OUTS1"
  fi
fi

if [ -f "$HOLD_RED" ] && [ ! -e "$CFG_RED" ]; then
  mv "$HOLD_RED" "$CFG_RED" && echo "D2_REDHF_CONFIG_RESTORED $(date)" && mark "D2_REDHF_RESTORED"
else
  echo "ERROR: cannot restore redhf cfg (cfg_exists=$( [ -e "$CFG_RED" ] && echo 1 || echo 0 ) hold_exists=$( [ -f "$HOLD_RED" ] && echo 1 || echo 0 ))"
  fail "redhf rc=93 cfg_restore_failed"
fi
if [ -f "$HOLD_S1" ] && [ ! -e "$CFG_S1" ]; then
  mv "$HOLD_S1" "$CFG_S1" && echo "D1_SCH1_CONFIG_RESTORED $(date)" && mark "D1_SCH1_RESTORED"
else
  echo "WARN: cannot restore d1_sch1 cfg (cfg_exists=$( [ -e "$CFG_S1" ] && echo 1 || echo 0 ) hold_exists=$( [ -f "$HOLD_S1" ] && echo 1 || echo 0 ))"
  fail "d1_sch1 rc=93 cfg_restore_failed"
fi

# ---------------------------------------------------------------- start redhf
if [ ! -f "$CFG_RED" ] || [ -e "$OUTRED" ]; then
  echo "ABORT_REDHF: redhf cfg missing or output dir still exists"
  fail "redhf rc=95 cfg_missing_or_output_exists"
else
  echo "WAIT_GPU0_GPU1_FREE $(date)"
  if wait_used_below "$GPU0" 1024 900 && wait_used_below "$GPU1" 1024 900; then
    echo "=== REDHF_START $(date) GPU0+GPU1 ==="
    mark "REDHF_START"
    (
      mkdir -p "$OUTRED"
      echo "[redhf] START $(date) gpu=$GPU0,$GPU1 out=$OUTRED"
      CUDA_VISIBLE_DEVICES="$GPU0,$GPU1" torchrun --standalone --nproc_per_node=2 --master_port=7790 \
        tools/train/train.py -c ./configs/custom_obb/dota15/s_fz_rep3_cls6_168_d2_redhf.yml \
        --seed=0 --output-dir "$OUTRED" 2>&1 | tee "$OUTRED/train.log"
      rc=${PIPESTATUS[0]}
      echo "TRAIN_EXIT=$rc $(date)" | tee -a "$OUTRED/train.log"
      echo "[redhf] END rc=$rc $(date)"
      if [ "$rc" -ne 0 ]; then fail "redhf rc=$rc $(date)"; fi
      mark "REDHF_END rc=$rc"
      exit "$rc"
    ) &
    P_RED=$!
    echo "PID_REDHF=$P_RED"
  else
    echo "ABORT_REDHF: GPU0/GPU1 did not become free"
    fail "redhf rc=94 GPU0_GPU1_not_free"
  fi
fi

# ---------------------------------------------------------------- D7/D8 after redhf
if [ -n "${P_RED:-}" ]; then
  wait "$P_RED"
  RED_RC=$?
  echo "REDHF_WAIT_DONE rc=$RED_RC $(date)"
else
  RED_RC=95
fi

if wait_used_below "$GPU0" 1024 600 && wait_used_below "$GPU1" 1024 600; then
  echo "=== D7_D8_START $(date) GPU0=D8 GPU1=D7 ==="
  mark "D7_D8_START"
  ( run_job d8_fbrt ./configs/custom_obb/dota15/s_fz_rep3_cls6_168_d8_fbrt.yml "$GPU0" "$OUTD8" || true ) &
  P_D8=$!
  ( run_job d7_hfsp ./configs/custom_obb/dota15/s_fz_rep3_cls6_168_d7_hfsp.yml "$GPU1" "$OUTD7" || true ) &
  P_D7=$!
  echo "PIDS D8=$P_D8 D7=$P_D7"
else
  echo "ABORT_D7_D8: GPU0/GPU1 did not become free after redhf"
  fail "d7_d8 rc=94 GPU0_GPU1_not_free"
fi

wait "$P_GPU2"
[ -n "${P_D8:-}" ] && wait "$P_D8"
[ -n "${P_D7:-}" ] && wait "$P_D7"

echo "ALL_WORKER_CHAINS_DONE $(date)"
FAILS=$(wc -l < "$FAILFILE")
echo "=== ALL_D4D8_DONE_V5 $(date) failures=$FAILS ==="
[ -s "$FAILFILE" ] && cat "$FAILFILE"
echo "$FAILS" > "$DONEFILE"
mark "ALL_DONE failures=$FAILS"
if [ "$FAILS" -eq 0 ]; then
  exit 0
fi
exit 1
