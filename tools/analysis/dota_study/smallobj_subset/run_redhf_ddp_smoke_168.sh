#!/bin/bash
sshpass -p 'cx123456' ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  -o ConnectTimeout=15 cx@192.168.1.168 'bash -s' <<'REMOTE'
#!/bin/bash
source /home/cx/miniconda3/etc/profile.d/conda.sh
conda activate deimv2
cd /home/cx/cx_dir/projects/model_research/deimv2_daod
if [ -e /tmp/d2_redhf_ddp_smoke ]; then echo "TMP OUT EXISTS"; ls -la /tmp/d2_redhf_ddp_smoke | head; rm -rf /tmp/d2_redhf_ddp_smoke; fi
export CUDA_VISIBLE_DEVICES=GPU-d72ff2a7-3e9a-f8c7-7cd3-e54aee88d564,GPU-3f1cb04c-7a4b-8fdc-f31f-8f22da34a075
SECONDS=0
torchrun --standalone --nproc_per_node=2 --master_port=7788 tools/train/train.py -c ./configs/custom_obb/dota15/s_fz_rep3_cls6_168_d2_redhf.yml --seed=0 --output-dir /tmp/d2_redhf_ddp_smoke -u train_dataloader.total_batch_size=4 sync_bn=true max_optimizer_steps=2 > /tmp/redhf_ddp_smoke_out.log 2>&1
rc=$?
echo "TORCHRUN_RC=$rc elapsed=${SECONDS}s"
echo "=== key log lines ==="
grep -aE "Rank |world_size|batch_size=|building train_dataloader|number of trainable|number of non-trainable|Start training|Step cap|Diagnostic|exit reason|Training time|loss_egss|OutOfMemory|Traceback|Error" /tmp/redhf_ddp_smoke_out.log | tail -25 | cut -c1-240
echo "=== log tail ==="
tail -8 /tmp/redhf_ddp_smoke_out.log | cut -c1-220
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader
REMOTE
