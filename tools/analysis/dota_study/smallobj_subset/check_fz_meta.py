#!/bin/bash
source /home/cx/miniconda3/etc/profile.d/conda.sh
conda activate deimv2
python - <<'PY'
import torch
from pathlib import Path
D = Path("/home/cx/cx_dir/projects/model_research/deimv2_daod/outputs/dota15_cls6_sp_fz")
for n in ("last.pth", "best_stg2.pth"):
    p = D / n
    ck = torch.load(p, map_location="cpu", weights_only=False)
    print(n, "meta:", ck.get("meta"), "last_epoch:", ck.get("last_epoch"))
PY
