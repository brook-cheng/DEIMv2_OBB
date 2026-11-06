#!/usr/bin/env python3
"""Oracle geometry ceiling per GT box: assume a perfect model predicts the training
target exactly, then measure how well each inverse mapping recovers the source GT.

For every jyz/val GT box:
  net_refit = repo training transform (scale corners anisotropically + repo fit)
  D2a: current production inverse (scale cx,cy,w,h; keep theta)
  D2b: net_refit corners -> inverse scale -> repo refit
  D2c: net_refit corners -> inverse scale -> proper least-squares rectangle fit
IoU of each reconstruction vs the original source GT.
"""
from __future__ import annotations
from pathlib import Path as _Path
_PROJ = _Path(__file__).resolve().parents[4]
OUT_ROOT = _PROJ / 'out' / 'deim_optimization' / 'stage2'

import json
import sys
from collections import defaultdict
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
from engine.deim.obb_geometry import affine_obb, xywhr_to_xyxyxyxy, xyxyxyxy_to_xywhr  # noqa: E402
from eval_five_views import best_rect_quad  # noqa: E402

OUT = OUT_ROOT / "refit_check"
DST = 1280
CLASSES = [c.strip() for c in (DATA / "classes_merged.txt").read_text(encoding="utf-8").splitlines() if c.strip()]


def area(p):
    x, y = p[:, 0], p[:, 1]
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2.0)


def iou(a, b):
    aa, ab = area(a), area(b)
    if aa <= 0 or ab <= 0:
        return 0.0
    inter, _ = cv2.intersectConvexConvex(np.asarray(a, np.float32), np.asarray(b, np.float32))
    u = aa + ab - float(inter)
    return float(inter) / u if u > 0 else 0.0


rows = []
for lp in sorted((DATA / "labels/val").glob("*.txt")):
    cands = list((DATA / "images/val").glob(lp.stem + ".*"))
    if not cands:
        continue
    try:
        with Image.open(cands[0]) as im:
            w, h = im.size
    except Exception:
        continue
    sx, sy = DST / w, DST / h
    w_, h_ = float(w), float(h)
    for ln in lp.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = ln.split()
        if len(parts) < 9:
            continue
        cls = int(parts[0]); v = [float(x) for x in parts[1:9]]
        src = np.array([[v[0] * w_, v[1] * h_], [v[2] * w_, v[3] * h_],
                        [v[4] * w_, v[5] * h_], [v[6] * w_, v[7] * h_]])
        box = xyxyxyxy_to_xywhr(torch.tensor(src[None, ...], dtype=torch.float64))
        net_box = affine_obb(box, sx=sx, sy=sy)
        net_poly = xywhr_to_xyxyxyxy(net_box)[0].numpy()

        # D2a: current production inverse
        a = net_box.clone()
        a[:, 0] *= w_ / DST; a[:, 1] *= h_ / DST
        a[:, 2] *= w_ / DST; a[:, 3] *= h_ / DST
        d2a = xywhr_to_xyxyxyxy(a)[0].numpy()

        inv = net_poly.copy(); inv[:, 0] /= sx; inv[:, 1] /= sy
        d2b = xywhr_to_xyxyxyxy(xyxyxyxy_to_xywhr(torch.tensor(inv[None, ...], dtype=torch.float64)))[0].numpy()
        d2c = best_rect_quad(inv)
        rows.append({"cls": cls, "iou_a": iou(d2a, src), "iou_b": iou(d2b, src), "iou_c": iou(d2c, src),
                     "asp": float(max(box[0, 2], box[0, 3]) / max(1e-9, min(box[0, 2], box[0, 3]))),
                     "aniso": max(sx / sy, sy / sx)})

per = defaultdict(lambda: {"a": [], "b": [], "c": []})
for r in rows:
    c = CLASSES[r["cls"]]
    per[c]["a"].append(r["iou_a"]); per[c]["b"].append(r["iou_b"]); per[c]["c"].append(r["iou_c"])
print(f"boxes={len(rows)}")
print(f"{'class':30s} {'n':>6s} {'D2a_iou_med':>12s} {'D2b_iou_med':>12s} {'D2c_iou_med':>12s} {'D2a_below0.5':>12s}")
out = {"n": len(rows), "per_class": {}}
for c, d in per.items():
    a = np.array(d["a"]); b = np.array(d["b"]); cc = np.array(d["c"])
    out["per_class"][c] = {"n": int(len(a)), "d2a_med": float(np.median(a)), "d2b_med": float(np.median(b)),
                           "d2c_med": float(np.median(cc)), "d2a_below_0.5_pct": float(100 * (a < 0.5).mean()),
                           "d2b_below_0.5_pct": float(100 * (b < 0.5).mean()),
                           "d2c_below_0.5_pct": float(100 * (cc < 0.5).mean())}
    print(f"{c:30s} {len(a):6d} {np.median(a):12.3f} {np.median(b):12.3f} {np.median(cc):12.3f} {100*(a<0.5).mean():11.1f}%")
a = np.array([r["iou_a"] for r in rows]); b = np.array([r["iou_b"] for r in rows]); cc = np.array([r["iou_c"] for r in rows])
print(f"{'ALL':30s} {len(a):6d} {np.median(a):12.3f} {np.median(b):12.3f} {np.median(cc):12.3f} {100*(a<0.5).mean():11.1f}%")
out["all"] = {"d2a_med": float(np.median(a)), "d2b_med": float(np.median(b)), "d2c_med": float(np.median(cc)),
              "d2a_below_0.5_pct": float(100 * (a < 0.5).mean())}
(OUT / "gt_geometry_ceiling.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
print("written", OUT / "gt_geometry_ceiling.json")
