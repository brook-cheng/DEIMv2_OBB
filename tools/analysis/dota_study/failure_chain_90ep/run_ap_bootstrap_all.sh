#!/usr/bin/env bash
# AP cluster bootstrap for all 12 checkpoints (local only). Skips nothing so
# baseline is prepared consistently; ~60s prepare + ~20s boot per run.
set -u
source /home/cx/apps/miniconda3/etc/profile.d/conda.sh
conda activate deimv2 || exit 1
cd /mnt/d/cx/thired/deimv2_daod || exit 1
HERE=tools/analysis/dota_study/failure_chain_90ep
OUT=out/dota_study/90ep_chain
LOG=$OUT/logs/ap_bootstrap_all.log
mkdir -p "$OUT/ap_boot" "$OUT/aggregates"
echo "$(date '+%F %T') AP_BOOT_START" >> "$LOG"
for spec in \
  "sfz last" "sfz best2" \
  "d1_sch1 last" "d1_sch1 best2" \
  "d2_tinyformer last" "d2_tinyformer best2" \
  "d1_sch2 last" "d1_sch2 best2" \
  "d3_qrefiner last" "d3_qrefiner best2" \
  "d5_dpgs last" "d5_dpgs best2"
do
  set -- $spec
  m=$1; ck=$2
  echo "$(date '+%F %T') PREPARE $m/$ck" >> "$LOG"
  python -u "$HERE/ap_bootstrap.py" --prepare --models "$m" --ckpts "$ck" >> "$LOG" 2>&1
  rc=$?
  if [ $rc -ne 0 ]; then echo "$(date '+%F %T') PREPARE_FAIL $m/$ck rc=$rc" >> "$LOG"; exit $rc; fi
  echo "$(date '+%F %T') BOOT $m/$ck" >> "$LOG"
  python -u "$HERE/ap_bootstrap.py" --boot --models "$m" --ckpts "$ck" >> "$LOG" 2>&1
  rc=$?
  if [ $rc -ne 0 ]; then echo "$(date '+%F %T') BOOT_FAIL $m/$ck rc=$rc" >> "$LOG"; exit $rc; fi
done
python -u "$HERE/ap_bootstrap.py" --aggregate >> "$LOG" 2>&1
echo "$(date '+%F %T') AP_BOOT_DONE rc=$?" >> "$LOG"
