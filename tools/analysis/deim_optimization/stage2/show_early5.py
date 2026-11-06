from pathlib import Path as _Path
_PROJ = _Path(__file__).resolve().parents[4]
OUT_ROOT = _PROJ / 'out' / 'deim_optimization' / 'stage2'
import json
from pathlib import Path
p = Path("/mnt/d/cx/thired/deimv2_daod/out/deim_optimization/stage2/eval5/summary5.json")
s = json.loads(p.read_text(encoding="utf-8"))
views = s["views"]
order = ["D1_net", "D1_exact", "D2a_current", "D2b_candidate", "D2c_properfit"]
print("images:", s["images"])
print(f"{'class':30s} {'gt':>5s} " + " ".join(f"{v:>9s}" for v in ["D1_net", "D1_exact", "D2a", "D2b", "D2c"]))
for c in views["D1_net"]["per_class"]:
    row = [f"{c:30s}", f"{views['D1_net']['per_class'][c]['n_gt']:5d}"]
    for v in order:
        ap = views[v]["per_class"].get(c, {}).get("ap50", float("nan"))
        row.append(f"{ap:9.4f}" if ap == ap else "      n/a")
    print(" ".join(row))
print()
print("overall:", {v: round(views[v]["mAP50"], 4) for v in order})
print("overall ap75:", {v: round(views[v]["mAP75"], 4) for v in order})
print("overall ap5095:", {v: round(views[v]["mAP50_95"], 4) for v in order})
