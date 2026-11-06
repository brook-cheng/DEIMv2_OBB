#!/usr/bin/env bash
set -uo pipefail
ROOT=/mnt/d/cx/thired/deimv2_daod
PY=/home/cx/apps/deim_ab/bin/python
LOG=$ROOT/out/deim_optimization/stage2
mkdir -p "$LOG"
{
  date '+%F %T infer_start'
  cd "$ROOT" || exit 1
  $PY tools/analysis/deim_optimization/stage2/run_deim_val_infer.py
  rc=$?
  date '+%F %T infer_end'
  echo "INFER_EXIT=$rc"
} > "$LOG/infer_stdout.log" 2> "$LOG/infer_stderr.log"
