#!/bin/bash
sshpass -p 'cx123456' ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  -o ConnectTimeout=15 cx@192.168.1.168 '
echo "=== HOST / TIME ==="; hostname; date
echo "=== TMUX SESSIONS ==="; tmux ls 2>&1 || echo NO_TMUX
echo "=== TMUX SESSION 0 CAPTURE (last 40 lines) ==="; tmux capture-pane -p -t 0 -S -40 2>&1 | tail -40
echo "=== TRAIN PROCESSES ==="; ps aux | grep -E "train.py|train_head" | grep -v grep | head -8
echo "=== GPU ==="; nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv 2>&1 | head -8
echo "=== GPU PROCESSES ==="; nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv 2>&1 | head -8
echo "=== REPO STATE ==="; cd ~/cx_dir/projects/model_research/deimv2_daod 2>/dev/null && git log -1 --oneline && git status --porcelain -uall | head -10 || echo REPO_MISSING
echo "=== OUTPUT DIRS ==="; ls -ld ~/cx_dir/projects/model_research/deimv2_daod/outputs/dota15_cls6* 2>/dev/null || echo NO_OUTPUT_DIR
'
