#!/bin/bash
set -u
source /home/cx/apps/miniconda3/etc/profile.d/conda.sh
conda activate deimv2
cd /mnt/d/cx/thired/deimv2_daod
OUT=out/dota_study/90ep_chain
mkdir -p "$OUT/logs"
for spec in \
  "sfz best2" \
  "d1_sch1 last" "d1_sch1 best2" \
  "d2_tinyformer last" "d2_tinyformer best2" \
  "d1_sch2 last" "d1_sch2 best2" \
  "d3_qrefiner last" "d3_qrefiner best2" \
  "d5_dpgs last" "d5_dpgs best2" \
  "sfz last"
do
  set -- $spec
  m=$1; ck=$2
  if [ -f "$OUT/shards/$m/$ck/_DONE" ]; then
    echo "$(date '+%F %T') SKIP $m/$ck already done" >> "$OUT/logs/collect_all.log"
    continue
  fi
  echo "$(date '+%F %T') START $m/$ck" >> "$OUT/logs/collect_all.log"
  python -u tools/analysis/dota_study/failure_chain_90ep/collect_chain.py \
    --model "$m" --ckpt "$ck" --out "$OUT" --shard-size 250 \
    > "$OUT/logs/collect_${m}_${ck}.log" 2>&1
  rc=$?
  echo "$(date '+%F %T') END $m/$ck rc=$rc" >> "$OUT/logs/collect_all.log"
done
echo "$(date '+%F %T') ALL_COLLECT_DONE" >> "$OUT/logs/collect_all.log"
