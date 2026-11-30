#!/bin/bash
# Batch-size memory probe: try bs=16,12,8,4 on GPU1, ~90s each.
cd /mnt/disk8t/cx_dir/projects/deimv2_daod || exit 1
source /home/cx/miniconda3/etc/profile.d/conda.sh
conda activate deimv2

RESULT=outputs/head_only_rep3/bs_probe_results.txt
mkdir -p outputs/head_only_rep3/bs_probe
: > "$RESULT"
echo "bs_probe $(date)" >> "$RESULT"

for BS in 16 12 8 4; do
    echo "===== probing bs=$BS $(date +%H:%M:%S) =====" | tee -a "$RESULT"
    LOG=outputs/head_only_rep3/bs_probe/train_bs${BS}.log
    OUT=outputs/head_only_rep3/bs_probe/out_bs${BS}
    mkdir -p "$OUT"
    # monitor peak memory in background (every 1s)
    PEAKF=/tmp/peak_bs${BS}.txt
    echo 0 > "$PEAKF"
    ( for i in $(seq 1 95); do
        M=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 1 2>/dev/null | head -1)
        [ -n "$M" ] && [ "$M" -gt "$(cat "$PEAKF")" ] 2>/dev/null && echo "$M" > "$PEAKF"
        sleep 1
      done ) &
    MON=$!
    # run training for 85s under timeout
    CUDA_VISIBLE_DEVICES=1 PYTHONPATH=/mnt/disk8t/cx_dir/projects/deimv2_daod \
    DSH_REPO_ROOT=/mnt/disk8t/cx_dir/projects/deimv2_daod \
      timeout 85 python /tmp/head_only_latest.py \
      --tuning outputs/dota15_sp_ft_rep3/best_stg2.pth \
      --output-dir "$OUT" --epoches 1 --lr 1e-4 --bs $BS \
      > "$LOG" 2>&1
    RC=$?
    kill "$MON" 2>/dev/null
    wait "$MON" 2>/dev/null
    PEAK=$(cat "$PEAKF")
    # classify outcome
    OOM=$(grep -c -i 'out of memory\|CUDA OOM\|RuntimeError.*CUDA' "$LOG")
    ITER=$(grep -o '[0-9]*/[0-9]* \[' "$LOG" | tail -1)
    echo "bs=$BS rc=$RC peak_gpu1=${PEAK}MiB oom_hits=$OOM last_iter=$ITER" | tee -a "$RESULT"
    if [ "$OOM" -gt 0 ]; then
        echo "  -> OOM, skip larger batches" | tee -a "$RESULT"
    fi
    sleep 5
done
echo "=== DONE $(date) ===" | tee -a "$RESULT"
cat "$RESULT"
