"""Summarize detector-variant AP (encoder-only / pre-only / hybrid / FDR baseline)."""
import json
from pathlib import Path

ROOT = Path("/home/cx/cx_dir/work/dota_study")
LOCAL = Path("/mnt/d/cx/thired/deimv2_daod/out/dota_study")
VARIANTS = ["enc", "pre", "hybrid", "base"]
NAMES = {"enc": "encoder-only", "pre": "pre-only", "hybrid": "hybrid(pre box + LQE score)", "base": "FDR baseline"}

rows = {}
for v in VARIANTS:
    for base in (ROOT, LOCAL):
        f = base / f"detector_variants_full/eval_{v}.json"
        if f.exists():
            rows[v] = json.loads(f.read_text())
            break

print("variant, best_cfg, mAP50, mAP75")
for v in VARIANTS:
    d = rows.get(v)
    if not d:
        print(v, "missing")
        continue
    best = d["best"]
    # best config's per-class
    cfg = next(c for c in d["configs"] if c["score_thr"] == best["score_thr"] and c["nms_thr"] == best["nms_thr"])
    print(f"{NAMES[v]:30s} score>={best['score_thr']:.2f} nms={best['nms_thr']} "
          f"mAP50={best['mAP50']*100:.2f} mAP75={best['mAP75']*100:.2f}")
    for c in ["small-vehicle", "container-crane", "bridge", "ship", "plane", "tennis-court"]:
        if c in cfg["per_class"]:
            r = cfg["per_class"][c]
            print(f"    {c:22s} AP50={r['ap50']*100:6.2f} AP75={r['ap75']*100:6.2f} n={r['n']}")
