#!/bin/bash
# Launch direction-1 scheme-2 (LtD ResamplerNet) training on 168 GPU0 (32GB 4080S).
set -e
REPO=/home/cx/cx_dir/projects/model_research/deimv2_daod
OUT=$REPO/outputs/dota15_cls6_s_fz_d1_sch2
cd "$REPO"
if tmux has-session -t d1_sch2 2>/dev/null; then echo "tmux session d1_sch2 already exists"; tmux ls; exit 1; fi
if [ -e "$OUT" ]; then echo "OUTPUT DIR EXISTS: $OUT"; ls -la "$OUT" | head; exit 1; fi
mkdir -p "$OUT"

cat > /tmp/run_d1_sch2.sh <<'EOF'
#!/bin/bash
cd /home/cx/cx_dir/projects/model_research/deimv2_daod
source /home/cx/miniconda3/etc/profile.d/conda.sh
conda activate deimv2
export CUDA_VISIBLE_DEVICES=GPU-46e7fddf-01e8-8cf4-e1cc-4d1ca473274a
python tools/train/train.py -c ./configs/custom_obb/dota15/s_fz_rep3_cls6_168_d1_sch2.yml --device cuda:0 --seed=0 2>&1 | tee outputs/dota15_cls6_s_fz_d1_sch2/train.log
echo "TRAIN_EXIT=${PIPESTATUS[0]}"
EOF
chmod +x /tmp/run_d1_sch2.sh
tmux new-session -d -s d1_sch2 "/tmp/run_d1_sch2.sh"
tmux set-option -t d1_sch2 remain-on-exit on
sleep 10
echo "=== tmux ls ==="
tmux ls
echo "=== pane ==="
tmux list-panes -t d1_sch2 -F "#{pane_pid} #{pane_dead} #{pane_current_command}"
echo "=== train proc ==="
ps aux | grep "tools/train/train.py" | grep -v grep | grep sch2 | head -3 | cut -c1-200
echo "=== GPU ==="
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader
