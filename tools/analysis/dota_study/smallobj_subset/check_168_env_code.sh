#!/bin/bash
sshpass -p 'cx123456' ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  -o ConnectTimeout=15 cx@192.168.1.168 '
echo "=== HOST / TIME ==="; hostname; date
echo "=== shell env of tmux 0 pane ==="
P=$(tmux list-panes -t 0 -F "#{pane_pid}" | head -1)
echo "pane_pid=$P"
if [ -n "$P" ]; then tr "\0" "\n" < /proc/$P/environ 2>/dev/null | grep -E "CUDA_VISIBLE|CONDA_DEFAULT_ENV|CONDA_PREFIX=" | head -8; fi
echo "=== current shell CUDA env (login) ==="
echo "CUDA_VISIBLE_DEVICES=[${CUDA_VISIBLE_DEVICES:-<unset>}]"
echo "=== nvidia-smi ==="
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv 2>&1 | head -7
echo "=== GPU UUID -> index map ==="
nvidia-smi --query-gpu=index,uuid --format=csv,noheader 2>&1
echo "=== repo ==="
cd /home/cx/cx_dir/projects/model_research/deimv2_daod
git log -3 --oneline
git status --porcelain -uall | head -12
echo "=== key code markers ==="
grep -n "obb_angle_contract" engine/solver/_solver.py | head -8
grep -rn "shifted_v1" engine/ | head -8
echo "=== python / torch ==="
source /home/cx/miniconda3/etc/profile.d/conda.sh; conda activate deimv2
python -c "import torch; print(\"torch\", torch.__version__, \"cuda\", torch.version.cuda, \"n\", torch.cuda.device_count())" 2>&1 | tail -3
'
