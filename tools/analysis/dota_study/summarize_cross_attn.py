import json
from collections import defaultdict
from pathlib import Path

import numpy as np

p = Path("/mnt/d/cx/thired/deimv2_daod/out/dota_study/cross_attn_full.json")
d = json.loads(p.read_text())
rows = d["rows"]
print("rows:", len(rows), "layers:", d["summary"].get("layers"))
# filter reliable mappings
for iou_min in (0.0, 0.5):
    sub = [r for r in rows if r["iou"] >= iou_min]
    print(f"\n=== iou>={iou_min} n={len(sub)} ===")
    by = defaultdict(list)
    for r in sub:
        by[r["cls"]].append(r)
    for c in sorted(by, key=lambda c: len(by[c]), reverse=True):
        rs = by[c]
        if len(rs) < 20:
            continue
        lv = np.array([r["layer_levels"] for r in rs])  # [n,L,3]
        short = np.array([r["short"] for r in rs])
        small = short < 16
        print(f"{c:22s} n={len(rs):5d} small={small.sum():4d}")
        for li in (0, lv.shape[1] - 1):
            w = lv[:, li, :].mean(0)
            ws = lv[small, li, :].mean(0) if small.any() else np.zeros(3)
            print(f"  L{li}: all P3/P4/P5={w.round(3).tolist()} small={ws.round(3).tolist()}")
