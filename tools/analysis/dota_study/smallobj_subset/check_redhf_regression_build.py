from pathlib import Path
import sys
import torch
REPO = Path("/mnt/d/cx/thired/deimv2_daod")
sys.path.insert(0, str(REPO))
from engine.core import YAMLConfig

cfgs = [
    ("baseline_sfz", "s_fz_rep3_cls6_168.yml"),
    ("d1_sch1", "s_fz_rep3_cls6_168_d1_sch1.yml"),
    ("d1_sch2", "s_fz_rep3_cls6_168_d1_sch2.yml"),
    ("d2_tinyformer", "s_fz_rep3_cls6_168_d2_tinyformer.yml"),
    ("d2_redhf", "s_fz_rep3_cls6_168_d2_redhf.yml"),
]
for name, f in cfgs:
    try:
        c = YAMLConfig(str(REPO / "configs/custom_obb/dota15" / f), resume=None)
        m = c.model
        print(f"OK {name}: params={sum(p.numel() for p in m.parameters())/1e6:.3f}M redhf={getattr(m,'redhf',None) is not None} resampler={getattr(m,'resampler',None) is not None}", flush=True)
        del c, m
    except Exception as e:
        print(f"FAIL {name}: {type(e).__name__}: {e}", flush=True)
print("REG_BUILD_DONE")
