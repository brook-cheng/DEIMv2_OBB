from pathlib import Path as _Path
_PROJ = _Path(__file__).resolve().parents[4]
OUT_ROOT = _PROJ / 'out' / 'deim_optimization' / 'stage2'
import json
from pathlib import Path
p = Path("/mnt/d/cx/thired/deimv2_daod/out/deim_optimization/stage2/refit_check/gt_geometry_ceiling.json")
j = json.loads(p.read_text(encoding="utf-8"))
n = sum(v["n"] for v in j["per_class"].values())
def wavg(key):
    return sum(v[key] * v["n"] for v in j["per_class"].values()) / n
print(f"n={n}")
print(f"D2a below0.5 = {wavg('d2a_below_0.5_pct'):.2f}%")
print(f"D2b below0.5 = {wavg('d2b_below_0.5_pct'):.2f}%")
print(f"D2c below0.5 = {wavg('d2c_below_0.5_pct'):.2f}%")
print(f"D2a med(all json)={j['all']['d2a_med']:.4f} D2b={j['all']['d2b_med']:.4f} D2c={j['all']['d2c_med']:.4f}")
