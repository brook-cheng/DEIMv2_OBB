#!/bin/bash
source /home/cx/miniconda3/etc/profile.d/conda.sh
conda activate deimv2
echo "=== torch ==="
python -c 'import torch; print("torch", torch.__version__, "cuda", torch.version.cuda, "avail", torch.cuda.is_available(), "n", torch.cuda.device_count())'
echo "=== GPU procs detail ==="
nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv
echo "=== who owns GPU pids ==="
for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' '); do
    ps -o pid,user,etime,cmd -p "$p" --no-headers 2>/dev/null | cut -c1-110
done
echo "=== disk8t free ==="
df -h /mnt/disk8t | tail -1
