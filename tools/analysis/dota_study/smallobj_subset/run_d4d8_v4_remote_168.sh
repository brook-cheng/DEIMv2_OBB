#!/bin/bash
# 168-side v4 dispatcher for the 90-epoch rerun queue.
#
# Changes from the original D4-D8 watcher:
# 1. d1_sch1 is already running on the user's private host. It must NOT be
#    started on 168. The running v3 dispatcher is left untouched; its d1_sch1
#    config is temporarily moved aside, so the queued d1_sch1 launch fails
#    immediately after d1_sch2 finishes. The failed attempt is archived and
#    the config is restored. We never stop the running v3 parent shell.
# 2. GPU0 was previously reserved for d1_sch1 until the whole v3 queue ended.
#    Now GPU0 starts D5->D8 immediately after d1_sch2 ends. Once v3's
#    ALL_90EP_V3_DONE marker appears (redhf finished, GPU1+GPU2 free), D4 runs
#    on GPU1 and D6 on GPU2; D7 starts on GPU0 after D8 finishes (or at the
#    marker if D5+D8 already finished).
set -u

REPO=/home/cx/cx_dir/projects/model_research/deimv2_daod
V3_LOG=/tmp/run90_dispatch.log
LOG=/tmp/run_d4d8_dispatch.log
FAILFILE=/tmp/run_d4d8_dispatch.failures
DONEFILE=/tmp/run_d4d8_dispatch.done
STATUS=/tmp/run_d4d8_status.log
HOLD=/tmp/d1_sch1_skip_hold.yml
CFG_S1_REL=configs/custom_obb/dota15/s_fz_rep3_cls6_168_d1_sch1.yml
CFG_S1="$REPO/$CFG_S1_REL"
OUTS1="$REPO/outputs/dota15_cls6_s_fz_d1_sch1_90ep"
OUTS2="$REPO/outputs/dota15_cls6_s_fz_d1_sch2_90ep"

GPU0=GPU-46e7fddf-01e8-8cf4-e1cc-4d1ca473274a
GPU1=GPU-d72ff2a7-3e9a-f8c7-7cd3-e54aee88d564
GPU2=GPU-3f1cb04c-7a4b-8fdc-f31f-8f22da34a075

source /home/cx/miniconda3/etc/profile.d/conda.sh
conda activate deimv2
export PYTHONUNBUFFERED=1
cd "$REPO" || exit 1

HELD=0
restore_cfg() {
  if [ "$HELD" = "1" ] && [ -f "$HOLD" ] && [ ! -e "$CFG_S1" ]; then
    mv "$HOLD" "$CFG_S1" && echo "D1_SCH1_CONFIG_RESTORED $(date)"
  fi
  HELD=0
}
trap restore_cfg EXIT
trap 'echo "SIGNAL_TERM $(date)"; exit 143' TERM INT HUP

exec >> "$LOG" 2>&1
: > "$STATUS"
mark() { echo "$(date '+%F %T') $*" >> "$STATUS"; }
echo "=== D4D8 V4 START $(date) ==="
mark "V4_START"

if [ -e "$CFG_S1" ]; then
  if mv "$CFG_S1" "$HOLD"; then
    HELD=1
    echo "D1_SCH1_CONFIG_HELD $(date)"
    mark "D1_SCH1_HELD"
  else
    echo "ABORT_D4D8: could not hold d1_sch1 config $(date)"
    mark "ABORT_CFG_HOLD"
    echo "1" > "$DONEFILE"
    exit 1
  fi
elif [ -f "$HOLD" ]; then
  HELD=1
  echo "D1_SCH1_CONFIG_ALREADY_HELD $(date)"
  mark "D1_SCH1_ALREADY_HELD"
else
  echo "D1_SCH1_CONFIG_ABSENT_UNEXPECTED $(date)"
  mark "D1_SCH1_CFG_ABSENT"
fi

echo "WAIT_D1_SCH2_DONE $(date)"
while true; do
  if grep -aq "TRAIN_EXIT=" "$OUTS2/train.log" 2>/dev/null; then
    echo "D1_SCH2_EXIT_MARKER_SEEN $(date)"
    break
  fi
  if grep -aq "ALL_90EP_V3_DONE" "$V3_LOG" 2>/dev/null; then
    echo "D1_SCH2_WAIT_ENDED_BY_V3_DONE $(date)"
    break
  fi
  if ! tmux has-session -t run90_dispatch 2>/dev/null; then
    sleep 3
    if grep -aq "TRAIN_EXIT=" "$OUTS2/train.log" 2>/dev/null; then
      break
    fi
    echo "ABORT_D4D8: run90_dispatch vanished before d1_sch2 exit marker $(date)"
    mark "ABORT_NO_V3_WHILE_WAIT_S2"
    echo "1" > "$DONEFILE"
    exit 1
  fi
  sleep 20
done
mark "D1_SCH2_DONE"

echo "WAIT_D1_SCH1_SKIP_ATTEMPT $(date)"
while true; do
  # v3 launches d1_sch1 with a missing config; train.py exits immediately and
  # its wrapper writes TRAIN_EXIT=<nonzero> into this run's train.log.
  if grep -aq "TRAIN_EXIT=" "$OUTS1/train.log" 2>/dev/null; then
    echo "D1_SCH1_SKIP_ATTEMPT_EXITED $(date)"
    break
  fi
  if grep -aq "ALL_90EP_V3_DONE" "$V3_LOG" 2>/dev/null; then
    echo "D1_SCH1_SKIP_WAIT_ENDED_BY_V3_DONE $(date)"
    break
  fi
  if ! tmux has-session -t run90_dispatch 2>/dev/null; then
    sleep 3
    if grep -aq "TRAIN_EXIT=" "$OUTS1/train.log" 2>/dev/null; then
      break
    fi
    echo "ABORT_D4D8: run90_dispatch vanished during d1_sch1 skip $(date)"
    mark "ABORT_NO_V3_WHILE_WAIT_S1"
    echo "1" > "$DONEFILE"
    exit 1
  fi
  sleep 5
done
sleep 3

if [ -d "$OUTS1" ]; then
  SKIP_ARCHIVE="/tmp/dota15_cls6_s_fz_d1_sch1_90ep_skipped_attempt_$(date +%Y%m%d_%H%M%S)"
  if mv "$OUTS1" "$SKIP_ARCHIVE"; then
    echo "D1_SCH1_SKIPPED_DIR_ARCHIVED=$SKIP_ARCHIVE $(date)"
  else
    echo "WARN: could not archive d1_sch1 skipped attempt dir $(date)"
  fi
fi
restore_cfg
if [ -e "$CFG_S1" ]; then
  echo "D1_SCH1_SKIP_CONFIRMED config restored and no d1_sch1 launched $(date)"
  mark "D1_SCH1_SKIPPED"
else
  echo "WARN: d1_sch1 config missing after restore attempt $(date)"
  mark "D1_SCH1_RESTORE_WARN"
fi

export COMET_API_KEY="$(bash -ic 'printf %s "$COMET_API_KEY"' 2>/dev/null)"
echo "COMET_KEY_LEN=${#COMET_API_KEY}"
rm -f "$FAILFILE"
: > "$FAILFILE"

OUTD5="$REPO/outputs/dota15_cls6_s_fz_d5_dpgs_90ep"
OUTD8="$REPO/outputs/dota15_cls6_s_fz_d8_fbrt_90ep"
OUTD4="$REPO/outputs/dota15_cls6_s_fz_d4_gauss_90ep"
OUTD7="$REPO/outputs/dota15_cls6_s_fz_d7_hfsp_90ep"
OUTD6="$REPO/outputs/dota15_cls6_s_fz_d6_tasi_90ep"

run_job() {
  local name="$1" cfg="$2" gpu="$3" out="$4"
  mkdir -p "$out"
  echo "[$name] START $(date) gpu=$gpu cfg=$cfg out=$out"
  CUDA_VISIBLE_DEVICES="$gpu" python -u tools/train/train.py -c "$cfg" --device cuda:0 --seed=0 --output-dir "$out" 2>&1 | tee "$out/train.log"
  local rc=${PIPESTATUS[0]}
  echo "TRAIN_EXIT=$rc $(date)" | tee -a "$out/train.log"
  echo "[$name] END rc=$rc $(date)"
  if [ "$rc" -ne 0 ]; then
    echo "$name rc=$rc $(date)" >> "$FAILFILE"
  fi
  return "$rc"
}

gpu_used_mib() {
  local gpu="$1"
  nvidia-smi --query-compute-apps=gpu_uuid,used_memory --format=csv,noheader,nounits 2>/dev/null \
    | awk -F', ' -v g="$gpu" '$1==g {s+=$2} END {printf "%d\n", s+0}'
}

echo "WAIT_GPU0_FREE $(date)"
while true; do
  USED0="$(gpu_used_mib "$GPU0")"
  [ "${USED0:-0}" -lt 1024 ] && break
  echo "GPU0 still busy used_mib=${USED0:-unknown}; waiting $(date)"
  sleep 20
done
echo "GPU0_FREE $(date)"
mark "GPU0_FREE"

worker0() {
  run_job d5_dpgs ./configs/custom_obb/dota15/s_fz_rep3_cls6_168_d5_dpgs.yml "$GPU0" "$OUTD5" || true
  run_job d8_fbrt ./configs/custom_obb/dota15/s_fz_rep3_cls6_168_d8_fbrt.yml "$GPU0" "$OUTD8" || true
}

echo "=== D5_D8_START $(date) ==="
mark "D5_D8_START"
worker0 & P0=$!
echo "PID_GPU0_CHAIN D5+D8=$P0"

echo "WAIT_V3_DONE_FOR_D4_D6 $(date)"
while true; do
  if grep -aq "ALL_90EP_V3_DONE" "$V3_LOG" 2>/dev/null; then
    echo "V3_DONE_MARKER_SEEN $(date)"
    break
  fi
  if ! tmux has-session -t run90_dispatch 2>/dev/null; then
    sleep 3
    if grep -aq "ALL_90EP_V3_DONE" "$V3_LOG" 2>/dev/null; then
      break
    fi
    echo "ABORT_D4D8: run90_dispatch vanished without ALL_90EP_V3_DONE $(date)"
    mark "ABORT_NO_V3_DONE"
    echo "1" > "$DONEFILE"
    exit 1
  fi
  sleep 30
done
mark "V3_DONE"

# Let torchrun ranks fully exit and release the 32GB cards before starting D4/D6.
echo "WAIT_GPU1_GPU2_RELEASE $(date)"
for _ in 1 2 3 4 5 6; do
  USED1="$(gpu_used_mib "$GPU1")"
  USED2="$(gpu_used_mib "$GPU2")"
  echo "gpu_free_check used_mib GPU1=${USED1:-unknown} GPU2=${USED2:-unknown} $(date)"
  if [ "${USED1:-0}" -lt 1024 ] && [ "${USED2:-0}" -lt 1024 ]; then
    break
  fi
  sleep 20
done

echo "=== D4_D6_START $(date) ==="
mark "D4_D6_START"
( run_job d4_gauss ./configs/custom_obb/dota15/s_fz_rep3_cls6_168_d4_gauss.yml "$GPU1" "$OUTD4" || true ) & P1=$!
( run_job d6_tasi ./configs/custom_obb/dota15/s_fz_rep3_cls6_168_d6_tasi.yml "$GPU2" "$OUTD6" || true ) & P2=$!
echo "PIDS D4=$P1 D6=$P2"

echo "WAIT_GPU0_CHAIN_BEFORE_D7 $(date)"
wait "$P0"
echo "GPU0_CHAIN_DONE $(date)"
mark "D5_D8_DONE"
echo "=== D7_START $(date) ==="
mark "D7_START"
run_job d7_hfsp ./configs/custom_obb/dota15/s_fz_rep3_cls6_168_d7_hfsp.yml "$GPU0" "$OUTD7" || true
mark "D7_DONE"

wait "$P1"
wait "$P2"
echo "ALL_WORKER_CHAINS_DONE $(date)"
FAILS=$(wc -l < "$FAILFILE")
echo "=== ALL_D4D8_DONE $(date) failures=$FAILS ==="
[ -s "$FAILFILE" ] && cat "$FAILFILE"
echo "$FAILS" > "$DONEFILE"
mark "ALL_DONE failures=$FAILS"
if [ "$FAILS" -eq 0 ]; then
  exit 0
fi
exit 1
