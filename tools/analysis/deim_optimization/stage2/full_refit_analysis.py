#!/usr/bin/env python3
"""Full-val analysis of the OBB re-fit defect.

For every jyz/val GT box:
  - scale corners to 1280 (training-style anisotropic resize);
  - check label rectangle-ness (are the 4 source corners a proper rectangle?);
  - repo re-fit (xyxyxyxy_to_xywhr) and its "picked adjacent pair" validity;
  - a proper minimum-distance rectangle fit via vectorized orientation search;
  - polygon IoU of each fit vs the exact scaled quadrilateral.
"""
from __future__ import annotations
from pathlib import Path as _Path
_PROJ = _Path(__file__).resolve().parents[4]
OUT_ROOT = _PROJ / 'out' / 'deim_optimization' / 'stage2'

import json
import math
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
OUT.mkdir(parents=True, exist_ok=True)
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


def best_rect_fits(quads: np.ndarray, n_phi: int = 720):
    """quads (N,4,2) cyclic -> (N,4,2) minimum sum-of-squared-corner-distance rectangles."""
    N = quads.shape[0]
    c = quads.mean(axis=1)                    # (N,2)
    v1 = (quads[:, 1] - quads[:, 0]) / 2.0    # (N,2)
    v2 = (quads[:, 3] - quads[:, 0]) / 2.0
    phis = np.linspace(0, math.pi, n_phi, endpoint=False)
    best_loss = np.full(N, np.inf)
    best_uv = np.zeros((N, 2, 2))
    for phi in phis:
        e = np.array([math.cos(phi), math.sin(phi)])
        f = np.array([-math.sin(phi), math.cos(phi)])
        u = (v1 @ e)[:, None] * e[None, :]
        v = (v2 @ f)[:, None] * f[None, :]
        loss = np.sum((u - v1) ** 2, 1) + np.sum((v - v2) ** 2, 1)
        better = loss < best_loss
        best_loss = np.where(better, loss, best_loss)
        best_uv[better, 0, :] = u[better]
        best_uv[better, 1, :] = v[better]
    u, v = best_uv[:, 0, :], best_uv[:, 1, :]
    return np.stack([c + u + v, c + u - v, c - u - v, c - u + v], axis=1)


def main():
    files = sorted((DATA / "labels/val").glob("*.txt"))
    quads = []
    classes = []
    aspects = []
    anis = []
    for lp in files:
        ip_cands = list((DATA / "images/val").glob(lp.stem + ".*"))
        if not ip_cands:
            continue
        try:
            with Image.open(ip_cands[0]) as im:
                w, h = im.size
        except Exception:
            continue
        sx, sy = DST / w, DST / h
        with lp.open(encoding="utf-8", errors="ignore") as f:
            for ln in f:
                parts = ln.split()
                if len(parts) < 9:
                    continue
                try:
                    cls = int(parts[0]); v = [float(x) for x in parts[1:9]]
                except ValueError:
                    continue
                q = np.array([[v[0] * w * sx, v[1] * h * sy], [v[2] * w * sx, v[3] * h * sy],
                              [v[4] * w * sx, v[5] * h * sy], [v[6] * w * sx, v[7] * h * sy]])
                quads.append(q); classes.append(cls); aspects.append(w / h)
                anis.append(max(sx / sy, sy / sx))
    quads = np.stack(quads)
    cls_arr = np.array(classes)
    anis = np.array(anis)
    print("boxes:", quads.shape[0])

    # rectangle-ness of source labels (before scaling): check right angles & equality
    # rebuild source (divide back)
    scale = np.stack([aspects, [1.0] * len(aspects)], axis=1)  # placeholder
    # right-angle deviation from the scaled quad: angle between adjacent edges vs 90
    e01 = quads[:, 1] - quads[:, 0]
    e03 = quads[:, 3] - quads[:, 0]
    cosang = (e01 * e03).sum(1) / (np.linalg.norm(e01, axis=1) * np.linalg.norm(e03, axis=1) + 1e-12)
    right_angle_ok = np.abs(cosang) < 1e-3

    # repo fit
    box5 = xyxyxyxy_to_xywhr(torch.tensor(quads, dtype=torch.float64))
    repo = xywhr_to_xyxyxyxy(box5).numpy()
    d = np.linalg.norm(quads - quads[:, 0:1, :], axis=2)
    order = np.argsort(d, axis=1)
    picked = order[:, 1:3]
    valid = (picked == np.array([[1, 3]])) | (picked == np.array([[3, 1]]))

    best = best_rect_fits(quads)
    print("computing IoUs...")
    iou_repo = np.array([iou(quads[i], repo[i]) for i in range(len(quads))])
    iou_best = np.array([iou(quads[i], best[i]) for i in range(len(quads))])
    print(f"labels are rectangles (adjacent edges perpendicular): {right_angle_ok.mean()*100:.2f}%")
    print(f"invalid re-fit: {100*(~valid).mean():.2f}%")
    for name, m in [("valid", valid), ("invalid", ~valid)]:
        if m.sum():
            print(f"  {name}: n={m.sum()} repo_refit IoU med/p05={np.median(iou_repo[m]):.3f}/{np.percentile(iou_repo[m],5):.3f} "
                  f"best_fit IoU med/p05={np.median(iou_best[m]):.3f}/{np.percentile(iou_best[m],5):.3f}")

    per_class = {}
    for ci, cname in enumerate(CLASSES):
        m = cls_arr == ci
        if not m.any():
            continue
        per_class[cname] = {
            "n": int(m.sum()), "invalid_pct": float(100 * (~valid[m]).mean()),
            "repo_iou_med": float(np.median(iou_repo[m])),
            "best_iou_med": float(np.median(iou_best[m])),
            "repo_iou_med_invalid": float(np.median(iou_repo[m & ~valid])) if (m & ~valid).any() else None,
            "best_iou_med_invalid": float(np.median(iou_best[m & ~valid])) if (m & ~valid).any() else None,
        }
    summary = {
        "n_boxes": int(len(quads)),
        "label_rectangle_pct": float(100 * right_angle_ok.mean()),
        "invalid_pct": float(100 * (~valid).mean()),
        "repo_iou_med": float(np.median(iou_repo)),
        "best_iou_med": float(np.median(iou_best)),
        "invalid": {
            "n": int((~valid).sum()),
            "repo_iou_med": float(np.median(iou_repo[~valid])) if (~valid).any() else None,
            "best_iou_med": float(np.median(iou_best[~valid])) if (~valid).any() else None,
        },
        "anisotropy_buckets": {},
        "per_class": per_class,
    }
    for lo, hi in [(1.0, 1.2), (1.2, 1.5), (1.5, 2.0), (2.0, 3.0), (3.0, 99)]:
        m = (anis >= lo) & (anis < hi)
        if m.any():
            summary["anisotropy_buckets"][f"{lo}-{hi}"] = {
                "n": int(m.sum()), "invalid_pct": float(100 * (~valid[m]).mean()),
                "repo_iou_med": float(np.median(iou_repo[m])),
                "best_iou_med": float(np.median(iou_best[m])),
            }
            print(f"aniso[{lo},{hi}): n={m.sum()} invalid={100*(~valid[m]).mean():.2f}% "
                  f"repo_iou={np.median(iou_repo[m]):.3f} best_iou={np.median(iou_best[m]):.3f}")
    (OUT / "full_refit_analysis.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("written", OUT / "full_refit_analysis.json")


if __name__ == "__main__":
    main()
