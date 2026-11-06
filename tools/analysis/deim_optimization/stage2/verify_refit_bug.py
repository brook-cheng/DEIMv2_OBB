#!/usr/bin/env python3
"""Verify the OBB re-fit defect with ACTUAL OBBResize and a correct rectangle fit.

For sampled val images:
  - run real OBBResize to obtain fitted 1280 GT boxes;
  - compare fitted box against the exact scaled parallelogram;
  - flag cases where the re-fit picked a non-adjacent vertex pair;
  - compute a proper minimum-distance rectangle fit and compare IoU.
Also renders one invalid example for visual confirmation.
"""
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
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
DATA = Path("/mnt/d/project_data/model_test/deimv2_obb_train_data/jyz")
GEOM = Path("/mnt/d/cx/projects/01_DigitalSurveryCv2D/code/dl_momvc_v2/third_party/deimv2_obb")
sys.path.insert(0, str(GEOM))
from engine.deim.obb_geometry import xywhr_to_xyxyxyxy  # noqa: E402
from engine.data.transforms.obb_transforms import OBBResize  # noqa: E402

OUT = OUT_ROOT / "refit_check"
OUT.mkdir(parents=True, exist_ok=True)
DST = 1280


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


def best_rect_fit(p: np.ndarray) -> np.ndarray:
    """Minimum sum-of-squared-corner-distance rectangle for a cyclic quadrilateral."""
    c = p.mean(axis=0)
    v1 = (p[1] - p[0]) / 2.0
    v2 = (p[3] - p[0]) / 2.0
    best = (None, 1e18)
    for deg in np.arange(0, 180, 0.25):
        phi = math.radians(deg)
        e = np.array([math.cos(phi), math.sin(phi)])
        f = np.array([-math.sin(phi), math.cos(phi)])
        u = v1.dot(e) * e
        v = v2.dot(f) * f
        loss = float(np.sum((u - v1) ** 2) + np.sum((v - v2) ** 2))
        if loss < best[1]:
            best = ((u.copy(), v.copy()), loss)
    u, v = best[0]
    return np.array([c + u + v, c + u - v, c - u - v, c - u + v])


def render_example(img: Image.Image, exact: np.ndarray, repo_fit: np.ndarray, best: np.ndarray, out_path: Path):
    # draw in net (1280) space
    base = img.resize((DST, DST), Image.LANCZOS).convert("RGB")
    d = ImageDraw.Draw(base)

    def closed(p):
        return [tuple(q) for q in np.vstack([p, p[:1]])]

    d.line(closed(exact), fill=(20, 20, 20), width=3)
    d.line(closed(repo_fit), fill=(220, 30, 30), width=3)
    d.line(closed(best), fill=(20, 160, 40), width=2)
    d.text((10, 10), "black=exact transformed GT, red=repo refit, green=proper rectangle fit", fill=(0, 0, 0))
    base.save(out_path, quality=90)


def main():
    init = OBBResize([DST, DST])
    files = sorted((DATA / "images/val").glob("*.JPG"))[:20]
    rows = []
    example = None
    for ip in files:
        lp = DATA / "labels/val" / (ip.stem + ".txt")
        if not lp.exists():
            continue
        with Image.open(ip) as im:
            im = im.convert("RGB")
            w, h = im.size
        boxes = []
        for ln in lp.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = ln.split()
            if len(parts) < 9:
                continue
            v = [float(x) for x in parts[1:9]]
            poly = np.array([[v[0] * w, v[1] * h], [v[2] * w, v[3] * h],
                             [v[4] * w, v[5] * h], [v[6] * w, v[7] * h]])
            boxes.append((int(parts[0]), poly))
        if not boxes:
            continue
        # fit OBB box from source poly for OBBResize input
        from engine.deim.obb_geometry import xyxyxyxy_to_xywhr
        src_boxes = []
        for cls, poly in boxes:
            src_boxes.append(float(poly[0][0]))  # placeholder to keep structure
        # build tensor via fitting
        polyt = torch.tensor(np.stack([b[1] for b in boxes])[None, ...], dtype=torch.float64)
        box5 = xyxyxyxy_to_xywhr(polyt)[0]
        # labels & target; run real OBBResize
        tgt = {"boxes": box5.clone(), "labels": torch.tensor([b[0] for b in boxes], dtype=torch.long)}
        _, out_tgt, _ = init((im, tgt, None))
        fitted = xywhr_to_xyxyxyxy(out_tgt["boxes"]).numpy()
        sx, sy = DST / w, DST / h
        for (cls, poly), fit in zip(boxes, fitted):
            exact = poly.copy(); exact[:, 0] *= sx; exact[:, 1] *= sy
            d = np.linalg.norm(exact - exact[0], axis=1)
            picked = set(int(i) for i in np.argsort(d)[1:3])
            invalid = picked != {1, 3}
            best = best_rect_fit(exact)
            rows.append({"invalid": invalid, "iou_repo": iou(fit, exact), "iou_best": iou(best, exact),
                         "src_aspect": w / h, "aniso": max(sx / sy, sy / sx)})
            if invalid and example is None and iou(best, exact) - iou(fit, exact) > 0.25:
                example = (im, exact, fit, best)
    tot = len(rows)
    inv = [r for r in rows if r["invalid"]]
    val = [r for r in rows if not r["invalid"]]
    print(f"sampled boxes={tot} invalid={len(inv)} ({100*len(inv)/max(1,tot):.2f}%)")
    for name, sub in [("valid", val), ("invalid", inv)]:
        if sub:
            print(f"  {name}: n={len(sub)} repo_refit IoU median={np.median([r['iou_repo'] for r in sub]):.3f} "
                  f"best_fit IoU median={np.median([r['iou_best'] for r in sub]):.3f}")
    if example:
        render_example(*example, OUT / "refit_defect_example.jpg")
        print("saved", OUT / "refit_defect_example.jpg")
    (OUT / "refit_verify_sample.json").write_text(json.dumps({
        "sampled": tot, "invalid": len(inv),
        "valid": {"n": len(val), "iou_repo_med": float(np.median([r["iou_repo"] for r in val])) if val else None,
                  "iou_best_med": float(np.median([r["iou_best"] for r in val])) if val else None},
        "invalid": {"n": len(inv), "iou_repo_med": float(np.median([r["iou_repo"] for r in inv])) if inv else None,
                    "iou_best_med": float(np.median([r["iou_best"] for r in inv])) if inv else None},
    }, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
