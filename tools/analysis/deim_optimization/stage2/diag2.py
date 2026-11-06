#!/usr/bin/env python3
"""Second-level diagnosis: precision/recall, duplicates, class confusion on partial preds."""
from __future__ import annotations
from pathlib import Path as _Path
_PROJ = _Path(__file__).resolve().parents[4]
OUT_ROOT = _PROJ / 'out' / 'deim_optimization' / 'stage2'

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from eval_three_views import DATA, box_to_poly, hull, parse_label_file, poly_iou, poly_to_box, pr_at_threshold
import torch

GEOM = Path("/mnt/d/cx/projects/01_DigitalSurveryCv2D/code/dl_momvc_v2/third_party/deimv2_obb")
sys.path.insert(0, str(GEOM))

classes = [c.strip() for c in (DATA / "classes_merged.txt").read_text(encoding="utf-8").splitlines() if c.strip()]
preds = {}
with (OUT_ROOT / "preds" / "preds_val.jsonl").open(encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        preds[r["image"]] = r
print("images:", len(preds))

# build D1 view per image
per_cls_dets = defaultdict(list)
per_cls_gts = defaultdict(lambda: defaultdict(list))
confusion = Counter()
dup_stats = []
for name, rec in preds.items():
    w, h = rec["src_w"], rec["src_h"]
    sx, sy = 1280.0 / w, 1280.0 / h
    gts = []
    lp = DATA / "labels/val" / (Path(name).stem + ".txt")
    if lp.exists():
        for cls, poly in parse_label_file(lp, w, h):
            net = poly.copy(); net[:, 0] *= sx; net[:, 1] *= sy
            net_refit = box_to_poly(torch.tensor(poly_to_box(net)[None, :]).numpy()[0])
            gts.append((cls, hull(net_refit)))
            per_cls_gts[cls][name].append(hull(net_refit))
    dets = [(int(l), float(s), hull(box_to_poly(b))) for l, b, s in zip(rec["labels"], rec["boxes"], rec["scores"])]
    for cls, sc, poly in dets:
        per_cls_dets[cls].append((name, sc, poly))
    # duplicates among score>=0.3 same class
    hi = [(c, p) for c, s, p in dets if s >= 0.3]
    n_dup = 0
    for i in range(len(hi)):
        for j in range(i + 1, len(hi)):
            if hi[i][0] == hi[j][0] and poly_iou(hi[i][1], hi[j][1]) > 0.7:
                n_dup += 1
    if hi:
        dup_stats.append(n_dup / len(hi))
    # confusion: each GT matched to best-IoU pred (any class)
    for gcls, gpoly in gts:
        best, bcls = 0.0, -1
        for pcls, _s, ppoly in dets:
            v = poly_iou(gpoly, ppoly)
            if v > best:
                best, bcls = v, pcls
        if best >= 0.5 and bcls != gcls and bcls >= 0:
            confusion[(gcls, bcls)] += 1

print("\nper-class: GT, det@>=0.25, P/R@0.25(IoU.5), det@>=0.5, P/R@0.5")
for ci, cname in enumerate(classes):
    gts_by_img = dict(per_cls_gts.get(ci, {}))
    npos = sum(len(v) for v in gts_by_img.values())
    dets = sorted(per_cls_dets.get(ci, []), key=lambda x: -x[1])
    r25 = pr_at_threshold(dets, gts_by_img, npos, 0.25)
    r50 = pr_at_threshold(dets, gts_by_img, npos, 0.5)
    print(f"{cname:32s} gt={npos:5d} det25={r25['n_pred']:5d} P={r25['precision']:.3f} R={r25['recall']:.3f} "
          f"det50={r50['n_pred']:5d} P={r50['precision']:.3f} R={r50['recall']:.3f}")

print("\nduplicate rate at score>=0.3 (same class IoU>0.7 pairs / hi-score dets): median=", round(float(np.median(dup_stats)) if dup_stats else 0, 3))
print("class confusion top (GT class -> predicted class at IoU>=0.5):")
rev = {i: c for i, c in enumerate(classes)}
for (g, p), n in confusion.most_common(12):
    print(f"  {rev[g]} -> {rev[p]}: {n}")
