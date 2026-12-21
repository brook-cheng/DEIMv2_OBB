#!/bin/bash
# Launch the s_fz (frozen ViT-S/16, hidden 192, small_cls6) ablation on 168 GPU3
# in a persistent tmux session.
set -e
REPO=/home/cx/cx_dir/projects/model_research/deimv2_daod
OUT=$REPO/outputs/dota15_cls6_s_fz
cd "$REPO"
if tmux has-session -t s_fz 2>/dev/null; then
  echo "tmux session s_fz already exists; aborting"; tmux ls; exit 1
fi
mkdir -p "$OUT"

cat > /tmp/run_sfz.sh <<'EOF'
#!/bin/bash
cd /home/cx/cx_dir/projects/model_research/deimv2_daod
source /home/cx/miniconda3/etc/profile.d/conda.sh
conda activate deimv2
export CUDA_VISIBLE_DEVICES=GPU-643f8af8-7116-890f-29e5-1d576aedacbb
python tools/train/train.py -c ./configs/custom_obb/dota15/s_fz_rep3_cls6_168.yml --device cuda:0 --seed=0 2>&1 | tee outputs/dota15_cls6_s_fz/train.log
echo "TRAIN_EXIT=${PIPESTATUS[0]}"
EOF
chmod +x /tmp/run_sfz.sh
tmux new-session -d -s s_fz "/tmp/run_sfz.sh"
tmux set-option -t s_fz remain-on-exit on
sleep 8
echo "=== tmux ls ==="
tmux ls
echo "=== pane ==="
tmux list-panes -t s_fz -F "#{pane_pid} #{pane_dead} #{pane_current_command}"
echo "=== capture-pane tail ==="
tmux capture-pane -p -t s_fz -S -15 | tail -15 | cut -c1-160
echo "=== train process ==="
ps aux | grep "tools/train/train.py" | grep -v grep | head -3 | cut -c1-200
echo "=== GPU3 ==="
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader | sed -n '4p'
