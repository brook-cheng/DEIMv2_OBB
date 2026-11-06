#!/usr/bin/env python3
"""Clean vectorized recomputation of GT re-fit validity over full jyz/val."""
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
from engine.deim.obb_geometry import xywhr_to_xyxyxyxy, xyxyxyxy_to_xywhr  # noqa: E402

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
img_cache = {}
for lp in sorted((DATA / "labels/val").glob("*.txt")):
    cands = list((DATA / "images/val").glob(lp.stem + ".*"))
    if not cands:
        continue
    ip = cands[0]
    if ip.name not in img_cache:
        try:
            with Image.open(ip) as im:
                img_cache[ip.name] = im.size
        except Exception:
            continue
    w, h = img_cache[ip.name]
    sx, sy = DST / w, DST / h
    for ln in lp.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = ln.split()
        if len(parts) < 9:
            continue
        cls = int(parts[0]); v = [float(x) for x in parts[1:9]]
        src = np.array([[v[0] * w, v[1] * h], [v[2] * w, v[3] * h],
                        [v[4] * w, v[5] * h], [v[6] * w, v[7] * h]])
        e01 = src[1] - src[0]; e03 = src[3] - src[0]
        cosang = abs((e01 * e03).sum() / (np.linalg.norm(e01) * np.linalg.norm(e03) + 1e-12))
        net = src.copy(); net[:, 0] *= sx; net[:, 1] *= sy
        d = np.linalg.norm(net - net[0], axis=1)
        picked = set(int(i) for i in np.argsort(d)[1:3])
        valid = picked == {1, 3}
        box = xyxyxyxy_to_xywhr(torch.tensor(net[None, ...], dtype=torch.float64))
        fit = xywhr_to_xyxyxyxy(box)[0].numpy()
        rows.append({"cls": cls, "valid": valid, "iou": iou(fit, net), "rect": cosang < 1e-3,
                     "aniso": max(sx / sy, sy / sx), "src_aspect": w / h})

n = len(rows)
valid = np.array([r["valid"] for r in rows])
iou = np.array([r["iou"] for r in rows])
rect = np.array([r["rect"] for r in rows])
aniso = np.array([r["aniso"] for r in rows])
print(f"boxes={n} rect_source={100*rect.mean():.2f}% invalid={100*(~valid).mean():.2f}%")
print(f"repo-fit IoU vs exact quad: median={np.median(iou):.3f} p05={np.percentile(iou,5):.3f}")
for name, m in [("valid", valid), ("invalid", ~valid)]:
    if m.any():
        print(f"  {name}: n={int(m.sum())} ({100*m.mean():.2f}%) IoU median={np.median(iou[m]):.3f} p05={np.percentile(iou[m],5):.3f}")
out = {"n": n, "rect_pct": float(100*rect.mean()), "invalid_pct": float(100*(~valid).mean()),
       "iou_median": float(np.median(iou)), "iou_p05": float(np.percentile(iou, 5)),
       "valid": {"n": int(valid.sum()), "iou_median": float(np.median(iou[valid]))},
       "invalid": {"n": int((~valid).sum()), "iou_median": float(np.median(iou[~valid])) if (~valid).any() else None},
       "per_class": {}, "aniso": {}}
for ci, cname in enumerate(CLASSES):
    cm = np.array([r["cls"] == ci for r in rows])
    if cm.any():
        out["per_class"][cname] = {
            "n": int(cm.sum()), "invalid_pct": float(100*(~valid[cm]).mean()),
            "iou_median": float(np.median(iou[cm])),
            "iou_median_invalid": float(np.median(iou[cm & ~valid])) if (cm & ~valid).any() else None,
        }
for lo, hi in [(1.0, 1.2), (1.2, 1.5), (1.5, 2.0), (2.0, 3.0), (3.0, 99)]:
    m = (aniso >= lo) & (aniso < hi)
    if m.any():
        out["aniso"][f"{lo}-{hi}"] = {"n": int(m.sum()), "invalid_pct": float(100*(~valid[m]).mean()),
                                      "iou_median": float(np.median(iou[m]))}
        print(f"aniso[{lo},{hi}): n={int(m.sum())} invalid={100*(~valid[m]).mean():.2f}% iou_med={np.median(iou[m]):.3f}")
(OUT / "validity_clean.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
print("written", OUT / "validity_clean.json")
print(json.dumps(out["per_class"], ensure_ascii=False, indent=1))
