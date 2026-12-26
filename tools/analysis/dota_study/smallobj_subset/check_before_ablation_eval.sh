#!/bin/bash
sshpass -p 'cx123456' ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  -o ConnectTimeout=15 cx@192.168.1.168 '
REPO=/home/cx/cx_dir/projects/model_research/deimv2_daod
echo "=== TIME ==="; date
echo "=== GPU ==="; nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader
echo "=== CKPTS ==="
for d in dota15_cls6_s_fz dota15_cls6_s_fz_d1_sch1 dota15_cls6_s_fz_d1_sch2 dota15_cls6_s_fz_d2_tinyformer; do
  echo "-- $d"; ls -lh --time-style="+%m-%d %H:%M" $REPO/outputs/$d/last.pth $REPO/outputs/$d/best_stg2.pth 2>&1
done
echo "=== CONFIGS ==="
ls -l $REPO/configs/custom_obb/dota15/s_fz_rep3_cls6_168*.yml | awk "{print \$5, \$NF}"
echo "=== EVAL SCRIPT ==="; ls -l /tmp/smallobj_eval/ /tmp/smallobj_eval/eval_checkpoint_ap.py; grep -n "OUT =\|SIZE_BINS =" /tmp/smallobj_eval/eval_checkpoint_ap.py | head -5
echo "=== DATA ==="; ls /data/cx_dir/project_data/model_test/small_cls6/val_1024/images | wc -l; ls /data/cx_dir/project_data/model_test/small_cls6/val_1024/labelTxt | wc -l
echo "=== EXISTING JSONS ==="; ls -l $REPO/out/dota_study/q_supplement/ap_cls6_*sixbins.json
'
