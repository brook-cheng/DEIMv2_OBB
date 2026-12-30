#!/bin/bash
# M4 mechanism probes (local RTX 4060 Ti, frozen checkpoints; sequential).
set -u
source /home/cx/apps/miniconda3/etc/profile.d/conda.sh
conda activate deimv2 || exit 1
cd /mnt/d/cx/thired/deimv2_daod || exit 1
HERE=tools/analysis/dota_study/failure_chain_90ep
OUT=out/dota_study/90ep_chain
LOG=$OUT/logs/probes_run.log
echo "$(date '+%F %T') PROBES_START" >> "$LOG"
fail=0
for spec in \
  "d5_rescue probe_d5_rescue.py" \
  "d1_sch2_density probe_d1_sch2_density.py" \
  "d1_sch1_hf probe_d1_sch1_hf.py"
do
  set -- $spec
  name=$1; script=$2
  echo "$(date '+%F %T') START $name" >> "$LOG"
  python "$HERE/$script" --out "$OUT/probes" > "$OUT/logs/probe_${name}.log" 2>&1
  rc=$?
  echo "$(date '+%F %T') END $name rc=$rc" >> "$LOG"
  if [ "$rc" -ne 0 ]; then fail=$((fail+1)); fi
done
echo "$(date '+%F %T') PROBES_DONE failures=$fail" >> "$LOG"
exit "$fail"
