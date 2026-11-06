from pathlib import Path as _Path
_PROJ = _Path(__file__).resolve().parents[4]
OUT_ROOT = _PROJ / 'out' / 'deim_optimization' / 'stage2'
import json
from pathlib import Path
base = Path("/mnt/d/cx/thired/deimv2_daod/out/deim_optimization/stage2")
s = json.loads((base / "eval5/summary5.json").read_text(encoding="utf-8"))
views = s["views"]
order = ["D1_net", "D1_exact", "D2a_current", "D2b_candidate", "D2c_properfit"]
classes = list(views["D1_net"]["per_class"].keys())

# yolo per-class
y = json.loads((base / "yolo_ref/metrics.json").read_text(encoding="utf-8"))
yp = y.get("per_class", {})
yolo_ap50 = {}
if "ap50" in yp:
    for idx, api in zip(yp.get("ap_class_index", []), range(len(yp["ap50"]))):
        yolo_ap50[classes[idx]] = yp["ap50"][api]

print(f"images={s['images']}")
print("\noverall:")
for v in order:
    print(f"  {v:16s} mAP50={views[v]['mAP50']:.4f}  mAP75={views[v]['mAP75']:.4f}  mAP50-95={views[v]['mAP50_95']:.4f}")
print(f"  {'YOLOref':16s} mAP50={y['results_dict'].get('metrics/mAP50(B)'):.4f}  mAP50-95={y['results_dict'].get('metrics/mAP50-95(B)'):.4f}")

print(f"\n{'class':30s} {'gt':>5s} {'D1_net':>7s} {'D1x':>7s} {'D2a':>7s} {'D2b':>7s} {'D2c':>7s} {'YOLO':>7s} {'D2c-D2a':>8s}")
for c in classes:
    def ap(v):
        x = views[v]["per_class"].get(c, {}).get("ap50", float("nan"))
        return f"{x:7.4f}" if x == x else "    n/a"
    gt = views["D1_net"]["per_class"][c]["n_gt"]
    d2a = views["D2a_current"]["per_class"].get(c, {}).get("ap50", float("nan"))
    d2c = views["D2c_properfit"]["per_class"].get(c, {}).get("ap50", float("nan"))
    delta = f"{d2c-d2a:8.4f}" if (d2c == d2c and d2a == d2a) else "     n/a"
    yv = yolo_ap50.get(c, float("nan"))
    ys = f"{yv:7.4f}" if yv == yv else "    n/a"
    print(f"{c:30s} {gt:5d} {ap('D1_net')} {ap('D1_exact')} {ap('D2a_current')} {ap('D2b_candidate')} {ap('D2c_properfit')} {ys} {delta}")
