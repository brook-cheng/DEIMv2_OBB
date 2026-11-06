from pathlib import Path as _Path
_PROJ = _Path(__file__).resolve().parents[4]
OUT_ROOT = _PROJ / 'out' / 'deim_optimization' / 'stage2'
import json
from pathlib import Path
p = Path("/mnt/d/cx/thired/deimv2_daod/out/deim_optimization/stage2/eval5/summary5.json")
s = json.loads(p.read_text(encoding="utf-8"))
views = s["views"]
order = ["D1_net", "D1_exact", "D2a_current", "D2b_candidate", "D2c_properfit"]
for c in ["jyz_pin", "jyz_shackle", "jyz_strain", "jyz_zhusjyz", "jyz_xsjyz"]:
    print("==", c)
    for v in order:
        d = views[v]["per_class"].get(c, {})
        pr = d.get("pr_at_0.25", {})
        g = d.get("geometry", {})
        print(f"  {v:16s} ap50={d.get('ap50'):.4f} -> P={pr.get('precision'):.3f} R={pr.get('recall'):.3f} "
              f"npred={pr.get('n_pred')} geom_iou={g.get('iou',{}).get('median')} angle={g.get('angle_err_deg',{}).get('median')}")
