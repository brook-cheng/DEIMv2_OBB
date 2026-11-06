#!/usr/bin/env python3
"""Spot-check concrete elongated GT boxes: net-space match vs current/candidate source mapping."""
from __future__ import annotations
from pathlib import Path as _Path
_PROJ = _Path(__file__).resolve().parents[4]
OUT_ROOT = _PROJ / 'out' / 'deim_optimization' / 'stage2'

import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
DATA = Path("/mnt/d/project_data/model_test/deimv2_obb_train_data/jyz")
GEOM = Path("/mnt/d/cx/projects/01_DigitalSurveryCv2D/code/dl_momvc_v2/third_party/deimv2_obb")
sys.path.insert(0, str(GEOM))
sys.path.insert(0, str(HERE))
from engine.deim.obb_geometry import xywhr_to_xyxyxyxy, xyxyxyxy_to_xywhr  # noqa: E402
from eval_five_views import parse_label_file, hull, poly_iou, box_to_poly, poly_to_box, best_rect_quad  # noqa: E402

DST = 1280


def main():
    preds = {}
    with (OUT_ROOT / "preds" / "preds_val.jsonl").open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            preds[r["image"]] = r
    print("images:", len(preds))
    shown = 0
    for name, rec in preds.items():
        lp = DATA / "labels/val" / (Path(name).stem + ".txt")
        if not lp.exists():
            continue
        w, h = rec["src_w"], rec["src_h"]
        sx, sy = DST / w, DST / h
        gts = parse_label_file(lp, w, h)
        for cls, poly in gts:
            if cls != 1:  # jyz_zhusjyz
                continue
            box = poly_to_box(poly)
            asp = max(box[2], box[3]) / max(1e-9, min(box[2], box[3]))
            if asp < 2.5:
                continue
            src_poly = hull(poly)
            net_gt = poly.copy(); net_gt[:, 0] *= sx; net_gt[:, 1] *= sy
            net_gt = hull(box_to_poly(poly_to_box(net_gt)))
            best = None
            for lab, b, sc in zip(rec["labels"], rec["boxes"], rec["scores"]):
                if lab != 1 or sc < 0.3:
                    continue
                p = hull(box_to_poly(b))
                v = poly_iou(p, net_gt)
                if best is None or v > best[0]:
                    best = (v, b, sc)
            if best is None or best[0] < 0.5:
                continue
            net_iou, b, sc = best
            net_pred = hull(box_to_poly(b))
            a = [b[0] * w / DST, b[1] * h / DST, b[2] * w / DST, b[3] * h / DST, b[4]]
            d2a = hull(box_to_poly(a))
            inv = net_pred.copy(); inv[:, 0] /= sx; inv[:, 1] /= sy
            d2b = hull(box_to_poly(poly_to_box(inv)))
            d2c = hull(best_rect_quad(inv))
            print(f"\n{name}  src {w}x{h}  GT aspect={asp:.2f}")
            print(f"  net-space  IoU(pred, net GT refit) = {net_iou:.3f}  score={sc:.3f}")
            print(f"  source     IoU(net GT refit -> ?)  angle GT={math.degrees(float(box[4])):.1f}°")
            print(f"    D2a current  vs src GT = {poly_iou(d2a, src_poly):.3f}")
            print(f"    D2b candidate vs src GT = {poly_iou(d2b, src_poly):.3f}")
            print(f"    D2c properfit vs src GT = {poly_iou(d2c, src_poly):.3f}")
            shown += 1
            if shown >= 4:
                return


if __name__ == "__main__":
    main()
