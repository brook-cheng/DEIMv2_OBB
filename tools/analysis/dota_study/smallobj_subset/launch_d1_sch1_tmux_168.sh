#!/bin/bash
# Launch direction-1 scheme-1 (LtR ResizerNet) training on 168 GPU3 in tmux.
set -e
REPO=/home/cx/cx_dir/projects/model_research/deimv2_daod
OUT=$REPO/outputs/dota15_cls6_s_fz_d1_sch1
cd "$REPO"
if tmux has-session -t d1_sch1 2>/dev/null; then
  echo "tmux session d1_sch1 already exists; aborting"; tmux ls; exit 1
fi
if [ -e "$OUT" ]; then echo "OUTPUT DIR EXISTS: $OUT"; ls -la "$OUT" | head; exit 1; fi
mkdir -p "$OUT"

cat > /tmp/run_d1_sch1.sh <<'EOF'
#!/bin/bash
cd /home/cx/cx_dir/projects/model_research/deimv2_daod
source /home/cx/miniconda3/etc/profile.d/conda.sh
conda activate deimv2
export CUDA_VISIBLE_DEVICES=GPU-643f8af8-7116-890f-29e5-1d576aedacbb
python tools/train/train.py -c ./configs/custom_obb/dota15/s_fz_rep3_cls6_168_d1_sch1.yml --device cuda:0 --seed=0 2>&1 | tee outputs/dota15_cls6_s_fz_d1_sch1/train.log
echo "TRAIN_EXIT=${PIPESTATUS[0]}"
EOF
chmod +x /tmp/run_d1_sch1.sh
tmux new-session -d -s d1_sch1 "/tmp/run_d1_sch1.sh"
tmux set-option -t d1_sch1 remain-on-exit on
sleep 10
echo "=== tmux ls ==="
tmux ls
echo "=== pane ==="
tmux list-panes -t d1_sch1 -F "#{pane_pid} #{pane_dead} #{pane_current_command}"
echo "=== train process ==="
ps aux | grep "tools/train/train.py" | grep -v grep | head -3 | cut -c1-200
echo "=== GPU ==="
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader | sed -n '4p'
