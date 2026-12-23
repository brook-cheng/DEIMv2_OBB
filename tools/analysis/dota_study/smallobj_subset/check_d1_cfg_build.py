"""Check whether old baseline configs still build after DEIM.__inject__ gained 'resampler'."""
import sys
from pathlib import Path
REPO = Path("/mnt/d/cx/thired/deimv2_daod")
sys.path.insert(0, str(REPO))
from engine.core import YAMLConfig

for name in [
    "configs/custom_obb/dota15/s_fz_rep3_cls6_168.yml",
    "configs/custom_obb/dota15/s_fz_rep3_cls6_168_d1_sch1.yml",
]:
    try:
        cfg = YAMLConfig(str(REPO / name), resume=None)
        model = cfg.model
        n = sum(p.numel() for p in model.parameters())
        print(f"OK  {name}: params={n/1e6:.2f}M has_resampler={getattr(model, 'resampler', None) is not None}")
    except Exception as e:
        print(f"FAIL {name}: {type(e).__name__}: {e}")
