#!/bin/bash
# Queue D4-D8 behind the running 90-epoch v3 queue on 168.
# This script never touches the running v3 jobs; it only waits for v3's
# ALL_90EP_V3_DONE marker, then runs the five new configs in separate outputs.
set -u
REPO=/home/cx/cx_dir/projects/model_research/deimv2_daod
V3_LOG=/tmp/run90_dispatch.log
LOG=/tmp/run_d4d8_dispatch.log
FAILFILE=/tmp/run_d4d8_dispatch.failures
DONEFILE=/tmp/run_d4d8_dispatch.done

source /home/cx/miniconda3/etc/profile.d/conda.sh
conda activate deimv2
export PYTHONUNBUFFERED=1
cd "$REPO" || exit 1
exec >> "$LOG" 2>&1
echo "=== D4D8 WATCHER START $(date) ==="

# --- Wait for v3 completion. Do not start on a dead pane without its marker. ---
while true; do
  if grep -aq "ALL_90EP_V3_DONE" "$V3_LOG" 2>/dev/null; then
    echo "v3 done marker seen $(date)"
    break
  fi
  if ! tmux has-session -t run90_dispatch 2>/dev/null; then
    sleep 2
    if grep -aq "ALL_90EP_V3_DONE" "$V3_LOG" 2>/dev/null; then
      echo "v3 done marker seen $(date)"
      break
    fi
    echo "ABORT_D4D8: run90_dispatch session vanished without ALL_90EP_V3_DONE $(date)"
    echo "1" > "$DONEFILE"
    exit 1
  fi
  dead=$(tmux list-panes -t run90_dispatch -F '#{pane_dead}' 2>/dev/null | head -1)
  if [ "$dead" = "1" ]; then
    for _ in 1 2 3 4 5; do
      grep -aq "ALL_90EP_V3_DONE" "$V3_LOG" 2>/dev/null && break
      sleep 2
    done
    if grep -aq "ALL_90EP_V3_DONE" "$V3_LOG" 2>/dev/null; then
      echo "v3 done marker seen $(date)"
      break
    fi
    echo "ABORT_D4D8: run90_dispatch pane is dead without ALL_90EP_V3_DONE $(date)"
    echo "1" > "$DONEFILE"
    exit 1
  fi
  sleep 30
done

# Defensive: the queue log is appended to by every run; record what is present.
for d in dota15_cls6_s_fz_90ep dota15_cls6_s_fz_d1_sch1_90ep dota15_cls6_s_fz_d1_sch2_90ep dota15_cls6_s_fz_d2_tinyformer_90ep dota15_cls6_s_fz_d2_redhf_90ep dota15_cls6_s_fz_d3_qrefiner_90ep; do
  if [ -f "$REPO/outputs/$d/last.pth" ]; then
    echo "V3_OUTPUT_OK $d"
  else
    echo "V3_OUTPUT_MISSING $d"
  fi
done

GPU0=GPU-46e7fddf-01e8-8cf4-e1cc-4d1ca473274a
GPU1=GPU-d72ff2a7-3e9a-f8c7-7cd3-e54aee88d564
GPU2=GPU-3f1cb04c-7a4b-8fdc-f31f-8f22da34a075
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

# Balanced static plan (single-GPU bs6 each; ~40-44 h/job estimated at 90 epochs):
#   GPU0: D5 DPGS   -> D8 FBRT
#   GPU1: D4 Gauss  -> D7 HFSP
#   GPU2: D6 TASI
# D4-D8 fit in the 32 GB / 26 GB-free cards at bs6 (baseline-like memory;
# local bs1 GPU smoke showed +0.04..0.23 GiB alloc over baseline).
worker0() {
  run_job d5_dpgs ./configs/custom_obb/dota15/s_fz_rep3_cls6_168_d5_dpgs.yml "$GPU0" "$OUTD5" || true
  run_job d8_fbrt ./configs/custom_obb/dota15/s_fz_rep3_cls6_168_d8_fbrt.yml "$GPU0" "$OUTD8" || true
}
worker1() {
  run_job d4_gauss ./configs/custom_obb/dota15/s_fz_rep3_cls6_168_d4_gauss.yml "$GPU1" "$OUTD4" || true
  run_job d7_hfsp ./configs/custom_obb/dota15/s_fz_rep3_cls6_168_d7_hfsp.yml "$GPU1" "$OUTD7" || true
}
worker2() {
  run_job d6_tasi ./configs/custom_obb/dota15/s_fz_rep3_cls6_168_d6_tasi.yml "$GPU2" "$OUTD6" || true
}

echo "=== D4D8 START $(date) ==="
worker0 & P0=$!
worker1 & P1=$!
worker2 & P2=$!
echo "PIDS d5+d8=$P0 d4+d7=$P1 d6=$P2"
wait "$P0"; RC0=$?
wait "$P1"; RC1=$?
wait "$P2"; RC2=$?
FAILS=$(wc -l < "$FAILFILE")
echo "=== ALL_D4D8_DONE $(date) worker_rc=$RC0,$RC1,$RC2 failures=$FAILS ==="
[ -s "$FAILFILE" ] && cat "$FAILFILE"
echo "$FAILS" > "$DONEFILE"
if [ "$FAILS" -eq 0 ] && [ "$RC0" -eq 0 ] && [ "$RC1" -eq 0 ] && [ "$RC2" -eq 0 ]; then
  exit 0
fi
exit 1
