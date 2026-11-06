from pathlib import Path as _Path
_PROJ = _Path(__file__).resolve().parents[4]
OUT_ROOT = _PROJ / 'out' / 'deim_optimization' / 'stage2'
import json
from pathlib import Path
p = Path("/mnt/d/cx/thired/deimv2_daod/out/deim_optimization/stage2/refit_check/gt_geometry_ceiling.json")
j = json.loads(p.read_text(encoding="utf-8"))
a = j["all"]
print(f"ALL: D2a med={a['d2a_med']:.3f} below={a['d2a_below_0.5_pct']:.2f}% | "
      f"D2b med={a['d2b_med']:.3f} below={a['d2b_below_0.5_pct']:.2f}% | "
      f"D2c med={a['d2c_med']:.3f} below={a['d2c_below_0.5_pct']:.2f}%")
for c, v in j["per_class"].items():
    print(f"{c:30s} n={v['n']:5d} D2a {v['d2a_below_0.5_pct']:6.2f}%  D2b {v['d2b_below_0.5_pct']:6.2f}%  D2c {v['d2c_below_0.5_pct']:6.2f}%")
