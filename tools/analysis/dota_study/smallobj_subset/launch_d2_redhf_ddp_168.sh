#!/bin/bash
sshpass -p 'cx123456' ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  -o ConnectTimeout=15 cx@192.168.1.168 'bash -s' <<'REMOTE'
#!/bin/bash
set -e
REPO=/home/cx/cx_dir/projects/model_research/deimv2_daod
OUT=$REPO/outputs/dota15_cls6_s_fz_d2_redhf
cd "$REPO"
if tmux has-session -t d2_redhf 2>/dev/null; then echo "tmux session d2_redhf already exists"; tmux ls; exit 1; fi
if [ -e "$OUT" ]; then echo "OUTPUT DIR EXISTS: $OUT"; ls -la "$OUT" | head; exit 1; fi
mkdir -p "$OUT"

cat > /tmp/run_d2_redhf.sh <<'EOF'
#!/bin/bash
cd /home/cx/cx_dir/projects/model_research/deimv2_daod
source /home/cx/miniconda3/etc/profile.d/conda.sh
conda activate deimv2
export CUDA_VISIBLE_DEVICES=GPU-d72ff2a7-3e9a-f8c7-7cd3-e54aee88d564,GPU-3f1cb04c-7a4b-8fdc-f31f-8f22da34a075
torchrun --standalone --nproc_per_node=2 --master_port=7788 tools/train/train.py -c ./configs/custom_obb/dota15/s_fz_rep3_cls6_168_d2_redhf_bs4.yml --seed=0 2>&1 | tee outputs/dota15_cls6_s_fz_d2_redhf/train.log
echo "TRAIN_EXIT=${PIPESTATUS[0]}"
EOF
chmod +x /tmp/run_d2_redhf.sh
tmux new-session -d -s d2_redhf "/tmp/run_d2_redhf.sh"
tmux set-option -t d2_redhf remain-on-exit on
sleep 12
echo "=== tmux ls ==="
tmux ls
echo "=== pane ==="
tmux list-panes -t d2_redhf -F "#{pane_pid} #{pane_dead} #{pane_current_command}"
echo "=== procs ==="
ps aux | grep "tools/train/train.py" | grep -v grep | grep redhf | head -4 | cut -c1-200
echo "=== GPU ==="
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader
REMOTE
