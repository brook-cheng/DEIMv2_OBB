#!/usr/bin/env bash
set -uo pipefail
ROOT=/mnt/d/cx/thired/deimv2_daod
PY=/home/cx/apps/deim_ab/bin/python
LOG=$ROOT/out/deim_optimization/stage2
mkdir -p "$LOG"
{
  date '+%F %T eval5_start'
  cd "$ROOT" || exit 1
  $PY tools/analysis/deim_optimization/stage2/eval_five_views.py
  rc=$?
  date '+%F %T eval5_end'
  echo "EVAL5_EXIT=$rc"
} > "$LOG/eval5_stdout.log" 2> "$LOG/eval5_stderr.log"
