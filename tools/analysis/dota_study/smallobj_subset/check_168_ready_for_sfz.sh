#!/bin/bash
sshpass -p 'cx123456' ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  -o ConnectTimeout=15 cx@192.168.1.168 '
echo "=== HOST / TIME ==="; hostname; date
echo "=== REPO ==="
cd /home/cx/cx_dir/projects/model_research/deimv2_daod || exit 1
git log -3 --oneline
echo "--- status ---"
git status --porcelain -uall | head -20
echo "--- config check ---"
md5sum configs/custom_obb/dota15/s_fz_rep3_cls6_168.yml
grep -nE "total_batch_size|stop_epoch|hidden_dim|warmup_iter|finetune:|name: dinov3|weights_path|output_dir" configs/custom_obb/dota15/s_fz_rep3_cls6_168.yml | head -20
echo "=== WEIGHT ==="
ls -l ./ckpts/dinov3_vits16_pretrain_lvd1689m-08c60483.pth | head -2
echo "=== DATA ==="
ls -d /data/cx_dir/project_data/model_test/small_cls6/train_1024/images /data/cx_dir/project_data/model_test/small_cls6/val_1024/images 2>&1
echo "=== TMUX ==="
tmux ls 2>&1
echo "=== GPU ==="
nvidia-smi --query-gpu=index,name,uuid,memory.used,memory.total,utilization.gpu --format=csv 2>&1 | head -7
echo "=== GPU PROCS ==="
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_gpu_memory --format=csv 2>&1 | head -10
echo "=== TRAIN PROCS ==="
ps aux | grep -E "tools/train/train.py" | grep -v grep | head -5
echo "=== OUTPUT DIR ==="
ls -ld outputs/dota15_cls6_s_fz 2>&1
'
