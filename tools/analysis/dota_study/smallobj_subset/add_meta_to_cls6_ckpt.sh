#!/bin/bash
source /home/cx/miniconda3/etc/profile.d/conda.sh
conda activate deimv2
python - <<'PY'
import torch
from pathlib import Path
D = Path("/home/cx/cx_dir/projects/model_research/deimv2_daod/outputs/dota15_cls6")
src = D / "last.pth"
dst = D / "last_with_meta.pth"
assert src.exists(), "source missing"
assert not dst.exists(), "target already exists - abort to avoid overwrite"
ck = torch.load(src, map_location="cpu", weights_only=False)
assert "meta" not in ck, "source already has meta"
ck["meta"] = {"obb_angle_contract": "shifted_v1"}
torch.save(ck, dst)
print("wrote", dst, dst.stat().st_size)
# verify
ck2 = torch.load(dst, map_location="cpu", weights_only=False)
print("verify meta:", ck2.get("meta"))
print("verify last_epoch:", ck2.get("last_epoch"))
PY
