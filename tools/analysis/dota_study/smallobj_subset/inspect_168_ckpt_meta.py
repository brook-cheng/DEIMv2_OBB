#!/bin/bash
source /home/cx/miniconda3/etc/profile.d/conda.sh
conda activate deimv2
python - <<'PY'
import torch
from pathlib import Path
paths = {
    "cls6_last": "/home/cx/cx_dir/projects/model_research/deimv2_daod/outputs/dota15_cls6/last.pth",
    "fullcls_best_stg2": "/data/cx_dir/projects/model_research/deimv2_daod/outputs/dota15_sp_ft_rep3/best_stg2.pth",
}
for name, p in paths.items():
    ck = torch.load(p, map_location="cpu", weights_only=False)
    print("====", name, "====")
    print("  top-level keys:", list(ck.keys())[:10])
    meta = ck.get("meta")
    print("  meta present:", meta is not None, "type:", type(meta).__name__)
    if isinstance(meta, dict):
        print("  meta keys:", list(meta.keys()))
        print("  obb_angle_contract:", meta.get("obb_angle_contract"))
    # probe the head bias dimension used by classify_checkpoint_kind
    ms = ck.get("ema", {}).get("module") if isinstance(ck.get("ema"), dict) else ck.get("model", ck)
    for k in ("decoder.enc_bbox_head.layers.2.bias", "enc_bbox_head.layers.2.bias"):
        if k in ms:
            print(f"  {k}: shape={tuple(ms[k].shape)}")
            break
PY
