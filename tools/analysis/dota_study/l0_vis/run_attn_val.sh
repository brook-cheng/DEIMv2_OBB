#!/bin/bash
# Full val collection for the L0 visualization diagnostics (5297 images, single GPU).
# Used for the run reported in docs/engineering/20261120_0025_L0_output可视化诊断执行报告.md
# Review fix 20261120_0929 I07: enable pipefail so a failed python step cannot be
# masked by the downstream grep filters.
set -euo pipefail
source /home/cx/apps/miniconda3/etc/profile.d/conda.sh
conda activate deimv2
cd /mnt/d/cx/thired/deimv2_daod
echo "=== start $(date) ==="
LOG=/mnt/d/cx/thired/deimv2_daod/out/dota_study/l0_vis/collect_attn_val.log
mkdir -p "$(dirname "$LOG")"
python tools/analysis/dota_study/l0_vis/collect_attn.py \
  --config configs/custom_obb/dota15/sp_ft_rep3.yml \
  --checkpoint outputs/dota15_sp_ft_rep3/best_stg2.pth \
  --img-dir /mnt/d/project_data/public/DOTA-V1.5/split/val_1024/images \
  --gt-dir /mnt/d/project_data/public/DOTA-V1.5/split/val_1024/labelTxt \
  --out /mnt/d/cx/thired/deimv2_daod/out/dota_study/l0_vis/l0_vis_val_full.npz \
  --device cuda:0 --batch-size 4 2>&1 | tee "$LOG"
grep -v -e FutureWarning -e "weights_only" "$LOG" || true
echo "=== done $(date) ==="
