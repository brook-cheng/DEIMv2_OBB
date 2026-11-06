#!/usr/bin/env python3
"""Check whether the repo's OBB re-fit heuristic is valid for anisotropically scaled GT.

`xyxyxyxy_to_xywhr` assumes the two nearest vertices from corner 0 are its two
adjacent corners (true for a rectangle). After anisotropic scaling a rotated
rectangle becomes a parallelogram where this can fail; the function would then
pick the opposite corner and produce a wrong w/h/theta.

Outputs validity statistics on the full jyz/val GT and comparisons of the re-fit
rectangle vs the exact scaled parallelogram.
"""
from __future__ import annotations
from pathlib import Path as _Path
_PROJ = _Path(__file__).resolve().parents[4]
OUT_ROOT = _PROJ / 'out' / 'deim_optimization' / 'stage2'

import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
DATA = Path("/mnt/d/project_data/model_test/deimv2_obb_train_data/jyz")
GEOM = Path("/mnt/d/cx/projects/01_DigitalSurveryCv2D/code/dl_momvc_v2/third_party/deimv2_obb")
sys.path.insert(0, str(GEOM))
from engine.deim.obb_geometry import xywhr_to_xyxyxyxy, xyxyxyxy_to_xywhr  # noqa: E402

OUT = OUT_ROOT / "refit_check"
OUT.mkdir(parents=True, exist_ok=True)
CLASSES = [c.strip() for c in (DATA / "classes_merged.txt").read_text(encoding="utf-8").splitlines() if c.strip()]
DST = 1280


def area(p):
    x, y = p[:, 0], p[:, 1]
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2.0)


def iou(a, b):
    aa, ab = area(a), area(b)
    if aa <= 0 or ab <= 0:
        return 0.0
    try:
        inter, _ = cv2.intersectConvexConvex(np.asarray(a, np.float32), np.asarray(b, np.float32))
    except cv2.error:
        return 0.0
    u = aa + ab - float(inter)
    return float(inter) / u if u > 0 else 0.0


def refit(poly: np.ndarray):
    """Return (fitted_poly, picked_pair, valid_flag, exact_poly)."""
    t = torch.tensor(poly[None, ...], dtype=torch.float64)
    box = xyxyxyxy_to_xywhr(t)[0]
    fitted = xywhr_to_xyxyxyxy(box[None, :])[0].numpy()
    # which two vertices were picked as nearest from vertex 0?
    d = np.linalg.norm(poly - poly[0], axis=1)
    order = np.argsort(d)
    picked = tuple(int(x) for x in order[1:3])
    # adjacent corners in a cyclic 4-gon are indices 1 and 3
    valid = set(picked) == {1, 3}
    return fitted, picked, valid


def main():
    rows = []
    per_class = defaultdict(lambda: {"n": 0, "invalid": 0, "iou_valid": [], "iou_invalid": []})
    for lp in sorted((DATA / "labels/val").glob("*.txt")):
        ip = DATA / "images/val" / (lp.stem + ".JPG")
        if not ip.exists():
            cands = list((DATA / "images/val").glob(lp.stem + ".*"))
            if not cands:
                continue
            ip = cands[0]
        try:
            from PIL import Image
            with Image.open(ip) as im:
                w, h = im.size
        except Exception:
            continue
        sx, sy = DST / w, DST / h
        for ln in lp.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = ln.split()
            if len(parts) < 9:
                continue
            cls = int(parts[0]); v = [float(x) for x in parts[1:9]]
            src = np.array([[v[0] * w, v[1] * h], [v[2] * w, v[3] * h],
                            [v[4] * w, v[5] * h], [v[6] * w, v[7] * h]])
            net = src.copy(); net[:, 0] *= sx; net[:, 1] *= sy
            fit, picked, valid = refit(net)
            i = iou(fit, net)
            rows.append({"cls": cls, "valid": valid, "iou": i,
                         "anisotropy": max(sx / sy, sy / sx),
                         "src_aspect": w / h})
            c = per_class[CLASSES[cls]]
            c["n"] += 1
            c["invalid"] += int(not valid)
            c["iou_valid" if valid else "iou_invalid"].append(i)

    n = len(rows)
    inv = sum(1 for r in rows if not r["valid"])
    print(f"val GT boxes={n}, invalid-refit={inv} ({100*inv/max(1,n):.2f}%)")
    print("classes:", CLASSES)
    print("\nper-class invalid fraction and IoU(refit vs exact scaled quad):")
    for c, v in per_class.items():
        med_v = np.median(v["iou_valid"]) if v["iou_valid"] else float("nan")
        med_i = np.median(v["iou_invalid"]) if v["iou_invalid"] else float("nan")
        print(f"  {c:32s} n={v['n']:6d} invalid={v['invalid']:5d} ({100*v['invalid']/v['n']:5.2f}%) "
              f"iou_med(valid)={med_v:.3f} iou_med(invalid)={med_i:.3f}")

    # relation to anisotropy and angle
    print("\ninvalid fraction by source anisotropy bucket:")
    for lo, hi in [(1.0, 1.2), (1.2, 1.5), (1.5, 2.0), (2.0, 3.0), (3.0, 99)]:
        sub = [r for r in rows if lo <= r["anisotropy"] < hi]
        if sub:
            print(f"  aniso[{lo},{hi}): n={len(sub)} invalid={100*sum(1 for r in sub if not r['valid'])/len(sub):.2f}%")

    (OUT / "refit_validity.json").write_text(json.dumps({
        "n": n, "invalid": inv, "invalid_fraction": inv / max(1, n),
        "per_class": {k: {"n": v["n"], "invalid": v["invalid"],
                          "invalid_fraction": v["invalid"] / v["n"],
                          "iou_median_valid": float(np.median(v["iou_valid"])) if v["iou_valid"] else None,
                          "iou_median_invalid": float(np.median(v["iou_invalid"])) if v["iou_invalid"] else None}
                      for k, v in per_class.items()},
    }, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
