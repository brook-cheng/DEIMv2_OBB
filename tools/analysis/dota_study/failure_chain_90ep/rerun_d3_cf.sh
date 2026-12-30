#!/usr/bin/env bash
# Wait for the d5 CF arms to finish, then rerun the three d3 dose arms with the
# inf-safe residual interpolation (previous d3 arms were corrupted by inf-inf).
set -u
source /home/cx/apps/miniconda3/etc/profile.d/conda.sh
conda activate deimv2 || exit 1
REPO=/mnt/d/cx/thired/deimv2_daod
HERE="$REPO/tools/analysis/dota_study/failure_chain_90ep"
OUT="$REPO/out/dota_study/90ep_chain/cf"
cd "$REPO" || exit 1
LOG="$OUT/logs/rerun_d3.log"
while ! grep -q 'CF_DONE' "$OUT/logs/cf_run.log" 2>/dev/null; do
  sleep 20
done
echo "$(date '+%F %T') START_RERUN_D3" >> "$LOG"
fail=0
for spec in "d3_s0 0" "d3_s050 0.5" "d3_s1 1.0"; do
  set -- $spec
  name=$1; val=$2
  rm -f "$OUT/cf_${name}.json"
  rm -rf "$OUT/det_${name}"
  echo "$(date '+%F %T') START $name value=$val" >> "$LOG"
  python "$HERE/counterfactual_eval.py" --model d3_qrefiner --ckpt last \
    --mode d3_scale --value "$val" --name "$name" --out "$OUT" \
    > "$OUT/logs/${name}.log" 2>&1
  rc=$?
  echo "$(date '+%F %T') END $name rc=$rc" >> "$LOG"
  [ $rc -ne 0 ] && fail=$((fail+1))
done
echo "$(date '+%F %T') RERUN_D3_DONE failures=$fail" >> "$LOG"
exit $fail
