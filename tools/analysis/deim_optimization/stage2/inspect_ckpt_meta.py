from pathlib import Path as _Path
_PROJ = _Path(__file__).resolve().parents[4]
OUT_ROOT = _PROJ / 'out' / 'deim_optimization' / 'stage2'
import torch, json
p = "/mnt/d/cx/thired/deimv2_daod/outputs/test/jyz_l_fz_rep3_1280_last_0925.pth"
ckpt = torch.load(p, map_location="cpu", weights_only=False)
print("top-level keys:", list(ckpt.keys())[:20])
for k, v in ckpt.items():
    if k in ("model", "optimizer", "ema", "state_dict"):
        continue
    try:
        print(k, "=", str(v)[:300])
    except Exception:
        print(k, type(v))
