#!/bin/bash
cd /mnt/disk8t/cx_dir/projects/deimv2_daod
echo "=== HOST / TIME ==="; hostname; date
echo "=== TRAIN PROCESS ==="; ps -p 3598028 -o pid,etime --no-headers 2>/dev/null || echo FINISHED
echo "=== OUTPUT DIR ==="; ls -lh outputs/head_only_final/ 2>/dev/null | head -15
echo "=== LOG TAIL ==="; tail -25 outputs/head_only_final/train.log 2>/dev/null | cut -c1-150
echo "=== BEST STAT ==="; grep -iE 'best_stat|best epoch|restored|Training time|exit reason' outputs/head_only_final/train.log 2>/dev/null | tail -10 | cut -c1-140
echo "=== FINAL VAL SUMMARY ==="; grep -A10 -E 'Validation Summary|Test.*mAP' outputs/head_only_final/train.log 2>/dev/null | tail -20 | cut -c1-140
