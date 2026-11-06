#!/usr/bin/env python3
"""Diagnose early real-model evaluation: are net-space predictions aligned with GT?"""
from __future__ import annotations
from pathlib import Path as _Path
_PROJ = _Path(__file__).resolve().parents[4]
OUT_ROOT = _PROJ / 'out' / 'deim_optimization' / 'stage2'

import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from eval_three_views import (DATA, box_to_poly, hull, parse_label_file, poly_iou, poly_to_box)
import torch

GEOM = Path("/mnt/d/cx/projects/01_DigitalSurveryCv2D/code/dl_momvc_v2/third_party/deimv2_obb")
sys.path.insert(0, str(GEOM))

pred_path = OUT_ROOT / "preds" / "preds_val.jsonl"
preds = {}
with pred_path.open(encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        preds[r["image"]] = r

classes = [c.strip() for c in (DATA / "classes_merged.txt").read_text(encoding="utf-8").splitlines() if c.strip()]
all_scores = []
counts_det = Counter()
counts_gt = Counter()
best_ious = defaultdict(list)
n_gts = 0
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
            counts_gt[cls] += 1
    dets = [(int(l), float(s), hull(box_to_poly(b))) for l, b, s in zip(rec["labels"], rec["boxes"], rec["scores"])]
    all_scores.extend([d[1] for d in dets])
    counts_det.update(d[0] for d in dets)
    for cls, gpoly in gts:
        n_gts += 1
        best = 0.0
        for dl, ds, dpoly in dets:
            if dl != cls:
                continue
            v = poly_iou(gpoly, dpoly)
            if v > best:
                best = v
        best_ious[cls].append(best)

s = np.array(all_scores)
print(f"images={len(preds)}, dets={len(all_scores)}, gt={n_gts}")
print(f"score: min={s.min():.4f} median={np.median(s):.4f} p90={np.percentile(s,90):.4f} max={s.max():.4f}")

print("\nper-class GT count / det count / best-IoU median / recall@IoU0.5 (any score) / recall@0.5,score>=0.25")
for ci, cname in enumerate(classes):
    ious = np.array(best_ious.get(ci, []))
    if ious.size == 0:
        print(f"{cname:32s} gt=0 det={counts_det.get(ci,0)}")
        continue
    # recall with score threshold: recompute quickly
    print(f"{cname:32s} gt={ious.size:5d} det={counts_det.get(ci,0):6d} "
          f"bestIoU_med={np.median(ious):.3f} rec@0.5={float((ious>=0.5).mean()):.3f}")
