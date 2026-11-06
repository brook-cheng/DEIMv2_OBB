from pathlib import Path as _Path
_PROJ = _Path(__file__).resolve().parents[4]
OUT_ROOT = _PROJ / 'out' / 'deim_optimization' / 'stage2'
import json
from pathlib import Path
p = OUT_ROOT / "eval" / "summary.json"
s = json.loads(p.read_text(encoding="utf-8"))
for v in ["D1_net", "D2a_current", "D2b_candidate"]:
    print("==", v)
    for c, d in s["views"][v]["per_class"].items():
        ap50 = d["ap50"]; ap75 = d["ap75"]; ap = d["ap50_95"]
        print(f"  {c:30s} gt={d['n_gt']:5d} det={d['n_det']:6d} "
              f"ap50={ap50:.3f} ap75={ap75:.3f} ap5095={ap:.3f}")
