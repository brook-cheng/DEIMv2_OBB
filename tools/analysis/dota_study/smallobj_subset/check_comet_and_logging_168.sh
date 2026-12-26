#!/bin/bash
sshpass -p 'cx123456' ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  -o ConnectTimeout=15 cx@192.168.1.168 '
REPO=/home/cx/cx_dir/projects/model_research/deimv2_daod
echo "=== current env from non-interactive shell ==="
if [ -n "$COMET_API_KEY" ]; then echo "COMET_API_KEY=SET(len=${#COMET_API_KEY})"; else echo "COMET_API_KEY=UNSET"; fi
if [ -n "$COMET_WORKSPACE" ]; then echo "COMET_WORKSPACE=SET"; else echo "COMET_WORKSPACE=UNSET"; fi
echo "=== key mentions in rc files (names only) ==="
grep -l "COMET_API_KEY" ~/.bashrc ~/.profile ~/.bash_profile 2>/dev/null || echo "no COMET_API_KEY in rc files"
echo "=== comet_ml installed? ==="
source /home/cx/miniconda3/etc/profile.d/conda.sh; conda activate deimv2
python -c "import comet_ml; print(\"comet_ml\", comet_ml.__version__)" 2>&1 | tail -2
echo "=== Comet mentions in train logs ==="
for d in dota15_cls6_s_fz dota15_cls6_s_fz_d1_sch1 dota15_cls6_s_fz_d1_sch2 dota15_cls6_s_fz_d2_tinyformer dota15_cls6_s_fz_d2_redhf dota15_cls6_s_fz_d3_qrefiner; do
  n=$(grep -a -i -c "comet" $REPO/outputs/$d/train.log 2>/dev/null || true)
  echo "$d: comet_mentions=$n"
done
echo "=== output dirs contents ==="
ls $REPO/outputs/dota15_cls6_s_fz | head -20
echo "=== running train proc env COMET key presence (no value) ==="
for pid in $(ps -eo pid,cmd | grep "tools/train/train.py" | grep -v grep | awk "{print \$1}" | head -8); do
  present=$(tr "\0" "\n" < /proc/$pid/environ 2>/dev/null | grep -c "^COMET_API_KEY=" || true)
  echo "pid=$pid COMET_API_KEY_present=$present"
done
'
