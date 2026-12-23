from pathlib import Path
import sys
REPO = Path("/mnt/d/cx/thired/deimv2_daod")
sys.path.insert(0, str(REPO))
from engine.core import YAMLConfig
for name in ["s_fz_rep3_cls6_168.yml", "s_fz_rep3_cls6_168_d1_sch1.yml"]:
    c = YAMLConfig(str(REPO / "configs/custom_obb/dota15" / name), resume=None)
    d = c.yaml_cfg["DEIM"]
    print(name, "DEIM keys:", list(d.keys()), "resampler:", d.get("resampler", "<MISSING>"))
    for k in ("ResizerNet",):
        print("  ", k, c.yaml_cfg.get(k, "<MISSING>"))
