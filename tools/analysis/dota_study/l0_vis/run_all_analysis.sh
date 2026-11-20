#!/bin/bash
# Full analysis chain for the L0 visualization diagnostics (revision after review
# 20261120_0929).  Review I07 closure: every final JSON must be produced by this
# versioned entry point -- no hand-patched JSON in out/ and no dependency on
# v_extra.py / patch scripts.
#
# Usage (WSL): bash tools/analysis/dota_study/l0_vis/run_all_analysis.sh
set -euo pipefail
source /home/cx/apps/miniconda3/etc/profile.d/conda.sh
conda activate deimv2
cd /mnt/d/cx/thired/deimv2_daod
D=tools/analysis/dota_study/l0_vis
echo "=== analysis chain start $(date) ==="
for s in v1_geometry v2_probe v3_response v4_attention v5_intervention c01_target_fidelity small_object_link_report plan_question_answers; do
  echo "--- ${s} $(date) ---"
  python "$D/${s}.py"
done
echo "--- verify_attn_weights $(date) ---"
python "$D/verify_attn_weights.py"
echo "--- verify_closure $(date) ---"
python "$D/verify_closure.py"
echo "=== analysis chain OK $(date) ==="
