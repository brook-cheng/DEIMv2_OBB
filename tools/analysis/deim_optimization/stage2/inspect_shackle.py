#!/usr/bin/env python3
"""Inspect near-square class (shackle/pin) predictions across coordinate views."""
from __future__ import annotations
from pathlib import Path as _Path
_PROJ = _Path(__file__).resolve().parents[4]
OUT_ROOT = _PROJ / 'out' / 'deim_optimization' / 'stage2'

import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
DATA = Path("/mnt/d/project_data/model_test/deimv2_obb_train_data/jyz")
GEOM = Path("/mnt/d/cx/projects/01_DigitalSurveryCv2D/code/dl_momvc_v2/third_party/deimv2_obb")
sys.path.insert(0, str(GEOM))
sys.path.insert(0, str(HERE))
from engine.deim.obb_geometry import xywhr_to_xyxyxyxy, xyxyxyxy_to_xywhr  # noqa: E402
from eval_five_views import parse_label_file, hull, poly_iou, box_to_poly, poly_to_box, best_rect_quad  # noqa: E402

DST = 1280
preds = {}
with (OUT_ROOT / "preds" / "preds_val.jsonl").open(encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        preds[r["image"]] = r

shown = 0
for name, rec in preds.items():
    lp = DATA / "labels/val" / (Path(name).stem + ".txt")
    if not lp.exists():
        continue
    w, h = rec["src_w"], rec["src_h"]
    sx, sy = DST / w, DST / h
    gts = parse_label_file(lp, w, h)
    for cls, poly in gts:
        if cls != 4:  # jyz_shackle
            continue
        box = poly_to_box(poly)
        asp = max(box[2], box[3]) / max(1e-9, min(box[2], box[3]))
        src_poly = hull(poly)
        net_gt = poly.copy(); net_gt[:, 0] *= sx; net_gt[:, 1] *= sy
        net_gt = hull(box_to_poly(poly_to_box(net_gt)))
        best = None
        for lab, b, sc in zip(rec["labels"], rec["boxes"], rec["scores"]):
            if lab != 4 or sc < 0.3:
                continue
            bb = box_to_poly(b)
            # D2a mapped
            a = [b[0] * w / DST, b[1] * h / DST, b[2] * w / DST, b[3] * h / DST, b[4]]
            pa = hull(box_to_poly(a))
            v = poly_iou(pa, src_poly)
            if best is None or v > best[0]:
                best = (v, b, sc, pa, hull(bb))
        if best is None or best[0] < 0.5:
            continue
        v, b, sc, pa, net_pred = best
        inv = net_pred.copy(); inv[:, 0] /= sx; inv[:, 1] /= sy
        pb = hull(best_rect_quad(inv))
        print(f"\n{name} src {w}x{h}")
        print(f"  src GT  : cx={box[0]:.1f} cy={box[1]:.1f} w={box[2]:.1f} h={box[3]:.1f} th={math.degrees(box[4]):.1f} asp={asp:.2f}")
        print(f"  net GT  : w={float(poly_to_box(net_gt)[2]):.1f} h={float(poly_to_box(net_gt)[3]):.1f} th={math.degrees(float(poly_to_box(net_gt)[4])):.1f}")
        print(f"  net pred: cx={b[0]:.1f} cy={b[1]:.1f} w={b[2]:.1f} h={b[3]:.1f} th={math.degrees(b[4]):.1f} score={sc:.3f}")
        print(f"  IoUs: net_pred vs net_gt={poly_iou(net_pred, net_gt):.3f}  D2a vs srcGT={v:.3f}  D2c vs srcGT={poly_iou(pb, src_poly):.3f}")
        shown += 1
        if shown >= 3:
            raise SystemExit
