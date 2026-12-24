#!/bin/bash
# Launch direction2-T (TinyFormer PBM) training on 168 GPU2 (4090D 49G, more free memory than GPU3).
set -e
REPO=/home/cx/cx_dir/projects/model_research/deimv2_daod
OUT=$REPO/outputs/dota15_cls6_s_fz_d2_tinyformer
cd "$REPO"
if tmux has-session -t d2_tinyformer 2>/dev/null; then echo "tmux session d2_tinyformer already exists"; tmux ls; exit 1; fi
if [ -e "$OUT" ]; then echo "OUTPUT DIR EXISTS: $OUT"; ls -la "$OUT" | head; exit 1; fi
mkdir -p "$OUT"

cat > /tmp/run_d2_tinyformer.sh <<'EOF'
#!/bin/bash
cd /home/cx/cx_dir/projects/model_research/deimv2_daod
source /home/cx/miniconda3/etc/profile.d/conda.sh
conda activate deimv2
export CUDA_VISIBLE_DEVICES=GPU-3f1cb04c-7a4b-8fdc-f31f-8f22da34a075
python tools/train/train.py -c ./configs/custom_obb/dota15/s_fz_rep3_cls6_168_d2_tinyformer.yml --device cuda:0 --seed=0 2>&1 | tee outputs/dota15_cls6_s_fz_d2_tinyformer/train.log
echo "TRAIN_EXIT=${PIPESTATUS[0]}"
EOF
chmod +x /tmp/run_d2_tinyformer.sh
tmux new-session -d -s d2_tinyformer "/tmp/run_d2_tinyformer.sh"
tmux set-option -t d2_tinyformer remain-on-exit on
sleep 10
echo "=== tmux ls ==="
tmux ls
echo "=== pane ==="
tmux list-panes -t d2_tinyformer -F "#{pane_pid} #{pane_dead} #{pane_current_command}"
echo "=== train proc ==="
ps aux | grep "tools/train/train.py" | grep -v grep | grep d2_tinyformer | head -3 | cut -c1-200
echo "=== GPU ==="
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader
