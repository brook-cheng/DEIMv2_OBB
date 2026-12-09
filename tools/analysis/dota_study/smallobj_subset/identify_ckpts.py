#!/bin/bash
source /home/cx/miniconda3/etc/profile.d/conda.sh
conda activate deimv2
python - <<'PY'
import torch
paths = {
    "cls6_last": "/home/cx/cx_dir/projects/model_research/deimv2_daod/outputs/dota15_cls6/last.pth",
    "cls6_best_stg1": "/home/cx/cx_dir/projects/model_research/deimv2_daod/outputs/dota15_cls6/best_stg1.pth",
    "fullcls_best_stg2": "/data/cx_dir/projects/model_research/deimv2_daod/outputs/dota15_sp_ft_rep3/best_stg2.pth",
}
for name, p in paths.items():
    ck = torch.load(p, map_location="cpu", weights_only=False)
    meta = ck.get("meta")
    ms = ck.get("ema", {}).get("module") if isinstance(ck.get("ema"), dict) else ck.get("model", ck)
    bias = ms.get("decoder.enc_bbox_head.layers.2.bias")
    print(f"=== {name} ===")
    print(f"  path: {p}")
    print(f"  top keys: {list(ck.keys())}")
    print(f"  meta: {meta}")
    print(f"  last_epoch: {ck.get('last_epoch')}")
    print(f"  head_bias_dim: {tuple(bias.shape) if bias is not None else None}")
PY
