#!/usr/bin/env bash
# M4 same-weight counterfactual full-val runner (local RTX 4060 Ti, sequential).
# Usage: bash run_counterfactuals.sh            # full val 2525 patches -> out/.../cf
#        LIMIT=4 bash run_counterfactuals.sh    # smoke -> out/.../cf_smoke
set -u
source /home/cx/apps/miniconda3/etc/profile.d/conda.sh
conda activate deimv2 || exit 1
REPO=/mnt/d/cx/thired/deimv2_daod
HERE="$REPO/tools/analysis/dota_study/failure_chain_90ep"
OUT="$REPO/out/dota_study/90ep_chain/cf"
LIMIT="${LIMIT:-}"
if [ -n "$LIMIT" ]; then
  OUT="$REPO/out/dota_study/90ep_chain/cf_smoke"
fi
mkdir -p "$OUT/logs"
LOG="$OUT/logs/cf_run.log"
cd "$REPO" || exit 1
echo "$(date '+%F %T') CF_START limit=${LIMIT:-none} out=$OUT" >> "$LOG"

run_arm() {
  local name="$1" model="$2" mode="$3" value="${4:-}"
  if [ -f "$OUT/cf_${name}.json" ]; then
    echo "$(date '+%F %T') SKIP $name (exists)" >> "$LOG"
    return 0
  fi
  local extra=()
  if [ -n "$value" ]; then extra+=(--value "$value"); fi
  if [ -n "$LIMIT" ]; then extra+=(--limit "$LIMIT"); fi
  echo "$(date '+%F %T') START $name model=$model mode=$mode value=${value:-none}" >> "$LOG"
  python "$HERE/counterfactual_eval.py" --model "$model" --ckpt last --mode "$mode" \
    --name "$name" --out "$OUT" "${extra[@]}" > "$OUT/logs/${name}.log" 2>&1
  local rc=$?
  echo "$(date '+%F %T') END $name rc=$rc" >> "$LOG"
  return $rc
}

fail=0
run_arm d1_sch1_bypass       d1_sch1       bypass_resizer     ""       || fail=$((fail+1))
run_arm d1_sch2_alpha0       d1_sch2       sch2_grid_alpha    0        || fail=$((fail+1))
run_arm d1_sch2_alpha050     d1_sch2       sch2_grid_alpha    0.5      || fail=$((fail+1))
run_arm d1_sch2_alpha1       d1_sch2       sch2_grid_alpha    1.0      || fail=$((fail+1))
run_arm d2_zero_f2           d2_tinyformer zero_f2            ""       || fail=$((fail+1))
run_arm d3_s0                d3_qrefiner   d3_scale           0        || fail=$((fail+1))
run_arm d3_s050              d3_qrefiner   d3_scale           0.5      || fail=$((fail+1))
run_arm d3_s1                d3_qrefiner   d3_scale           1.0      || fail=$((fail+1))
run_arm d5_r0                d5_dpgs       d5_ratio           0        || fail=$((fail+1))
run_arm d5_r0125             d5_dpgs       d5_ratio           0.125    || fail=$((fail+1))
run_arm d5_r025              d5_dpgs       d5_ratio           0.25     || fail=$((fail+1))
run_arm d5_r050              d5_dpgs       d5_ratio           0.5      || fail=$((fail+1))

echo "$(date '+%F %T') CF_DONE failures=$fail" >> "$LOG"
exit "$fail"
