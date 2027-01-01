#!/usr/bin/env bash
# Launch work_cls5 YOLO11x-OBB teacher training on 165 using its existing
# ultralytics_update checkout and the "ultralytics" conda environment.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONDA_ROOT="${CONDA_ROOT:-/home/cx/miniconda3}"
# shellcheck disable=SC1091
source "$CONDA_ROOT/etc/profile.d/conda.sh"
conda activate ultralytics

export ULTRALYTICS_REPO="${ULTRALYTICS_REPO:-/home/cx/cx_dir/third/ultralytics_update}"
if [ ! -f "$ULTRALYTICS_REPO/ultralytics/__init__.py" ]; then
  echo "ERROR: ultralytics source checkout not found at $ULTRALYTICS_REPO" >&2
  exit 2
fi
exec python "$HERE/train_work_cls5_teacher.py" "$@"
