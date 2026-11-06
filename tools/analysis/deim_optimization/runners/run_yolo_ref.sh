#!/usr/bin/env bash
set -uo pipefail
ROOT=/mnt/d/cx/thired/deimv2_daod
PY=/home/cx/apps/yoloe/bin/python
LOG=$ROOT/out/deim_optimization/stage2
mkdir -p "$LOG"
{
  date '+%F %T yolo_start'
  cd "$ROOT" || exit 1
  $PY tools/analysis/deim_optimization/stage2/run_yoloobb_val.py
  rc=$?
  date '+%F %T yolo_end'
  echo "YOLO_EXIT=$rc"
} > "$LOG/yolo_stdout.log" 2> "$LOG/yolo_stderr.log"
