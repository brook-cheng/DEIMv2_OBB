#!/usr/bin/env python3
"""Validate the robust OBB prototype on unit tests and the full jyz/val GT set."""
from __future__ import annotations
from pathlib import Path as _Path
_PROJ = _Path(__file__).resolve().parents[4]
OUT_ROOT = _PROJ / 'out' / 'deim_optimization' / 'prototype'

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
sys.path.insert(0, str(HERE))
DATA = Path("/mnt/d/project_data/model_test/deimv2_obb_train_data/jyz")
GEOM = Path("/mnt/d/cx/projects/01_DigitalSurveryCv2D/code/dl_momvc_v2/third_party/deimv2_obb")
sys.path.insert(0, str(GEOM))
from engine.deim.obb_geometry import xywhr_to_xyxyxyxy as repo_xywhr_to_quad
from engine.deim.obb_geometry import xyxyxyxy_to_xywhr as repo_quad_to_xywhr
from engine.deim.obb_geometry import affine_obb as repo_affine_obb  # noqa: E402

from robust_obb_fit import (_rect_to_xywhr, _xywhr_to_xyxyxyxy, affine_obb_robust,
                            inverse_obb_to_source, proper_rect_fit)  # noqa: E402

OUT = OUT_ROOT / "results"
OUT.mkdir(parents=True, exist_ok=True)
DST = 1280.0
CLASSES = [c.strip() for c in (DATA / "classes_merged.txt").read_text(encoding="utf-8").splitlines() if c.strip()]


def area(p):
    x, y = np.asarray(p)[:, 0], np.asarray(p)[:, 1]
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2.0)


def iou(a, b):
    aa, ab = area(a), area(b)
    if aa <= 0 or ab <= 0:
        return 0.0
    inter, _ = cv2.intersectConvexConvex(np.asarray(a, np.float32), np.asarray(b, np.float32))
    u = aa + ab - float(inter)
    return float(inter) / u if u > 0 else 0.0


def unit_tests():
    torch.manual_seed(0)
    results = {}
    # 1) proper fit of a true rectangle is exact
    boxes = torch.tensor([[100.0, 200.0, 80.0, 40.0, 0.3],
                          [50.0, 60.0, 30.0, 30.0, 1.2],
                          [500.0, 500.0, 200.0, 25.0, 2.6]], dtype=torch.float64)
    quads = _xywhr_to_xyxyxyxy(boxes)
    fit = proper_rect_fit(quads)
    diffs = []
    for b, f in zip(boxes, fit):
        q1 = repo_xywhr_to_quad(b[None])[0]
        q2 = repo_xywhr_to_quad(f[None])[0]
        diffs.append(iou(q1.numpy(), q2.numpy()))
    results["rectangle_fit_iou"] = diffs

    # 2) isotropic scale: robust affine should reproduce scaled rectangle exactly
    box = torch.tensor([[400.0, 300.0, 120.0, 60.0, 0.7]], dtype=torch.float64)
    out = affine_obb_robust(box, sx=0.5, sy=0.5)
    expected = [[200.0, 150.0, 60.0, 30.0, 0.7]]
    q_out = _xywhr_to_xyxyxyxy(out)[0].numpy()
    q_exp = _xywhr_to_xyxyxyxy(torch.tensor(expected, dtype=torch.float64))[0].numpy()
    results["isotropic_affine_iou"] = iou(q_out, q_exp)

    # 3) axis-aligned box under anisotropic scale: exact rectangle
    box = torch.tensor([[400.0, 300.0, 120.0, 60.0, 0.0]], dtype=torch.float64)
    out = affine_obb_robust(box, sx=0.5, sy=0.25)
    exp = [[200.0, 75.0, 60.0, 15.0, 0.0]]
    q_out = _xywhr_to_xyxyxyxy(out)[0].numpy()
    q_exp = _xywhr_to_xyxyxyxy(torch.tensor(exp, dtype=torch.float64))[0].numpy()
    results["axisaligned_anisotropic_iou"] = iou(q_out, q_exp)

    # 4) synthetic anisotropic rotated boxes: robust vs repo fit against exact quad
    rng = np.random.default_rng(0)
    rob_iou, repo_iou = [], []
    for _ in range(500):
        w = rng.uniform(20, 300); h = rng.uniform(10, 300)
        theta = rng.uniform(0, math.pi)
        box = torch.tensor([[0.0, 0.0, w, h, theta]], dtype=torch.float64)
        sx = rng.uniform(0.3, 1.0); sy = sx * rng.uniform(1.0, 2.5)
        exact = repo_xywhr_to_quad(box)[0].numpy()
        exact[:, 0] *= sx; exact[:, 1] *= sy
        rfit = repo_affine_obb(box, sx=sx, sy=sy)
        rq = repo_xywhr_to_quad(rfit)[0].numpy()
        bfit = affine_obb_robust(box, sx=sx, sy=sy)
        bq = _xywhr_to_xyxyxyxy(bfit)[0].numpy()
        rob_iou.append(iou(bq, exact))
        repo_iou.append(iou(rq, exact))
    results["synthetic_robust_iou_med"] = float(np.median(rob_iou))
    results["synthetic_repo_iou_med"] = float(np.median(repo_iou))
    results["synthetic_robust_better_pct"] = float(100 * np.mean(np.array(rob_iou) > np.array(repo_iou)))
    return results


def full_val_stats():
    per_class = defaultdict(lambda: {"n": 0, "robust_fwd_iou": [], "repo_fwd_iou": [],
                                     "robust_inv_oracle": [], "current_inv_oracle": []})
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
        for ln in lp.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = ln.split()
            if len(parts) < 9:
                continue
            cls = int(parts[0]); v = [float(x) for x in parts[1:9]]
            src_quad = np.array([[v[0] * w, v[1] * h], [v[2] * w, v[3] * h],
                                 [v[4] * w, v[5] * h], [v[6] * w, v[7] * h]])
            box = repo_quad_to_xywhr(torch.tensor(src_quad[None, ...], dtype=torch.float64))
            exact_net = repo_xywhr_to_quad(box)[0].numpy().copy()
            exact_net[:, 0] *= sx; exact_net[:, 1] *= sy
            # repo forward fit vs exact
            repo_net = repo_affine_obb(box, sx=sx, sy=sy)
            repo_poly = repo_xywhr_to_quad(repo_net)[0].numpy()
            # robust forward fit vs exact
            rob_net = affine_obb_robust(box, sx=sx, sy=sy)
            rob_poly = _xywhr_to_xyxyxyxy(rob_net)[0].numpy()
            # oracle inverses of the ROBUST forward target (ideal model + robust inverse)
            inv_oracle = inverse_obb_to_source(rob_net, w, h, DST)
            inv_poly = _xywhr_to_xyxyxyxy(inv_oracle)[0].numpy()
            # current production inverse of the repo target (for reference)
            cur = repo_net.clone()
            cur[:, 0] *= w / DST; cur[:, 1] *= h / DST
            cur[:, 2] *= w / DST; cur[:, 3] *= h / DST
            cur_poly = repo_xywhr_to_quad(cur)[0].numpy()
            c = CLASSES[cls]
            per_class[c]["n"] += 1
            per_class[c]["robust_fwd_iou"].append(iou(rob_poly, exact_net))
            per_class[c]["repo_fwd_iou"].append(iou(repo_poly, exact_net))
            per_class[c]["robust_inv_oracle"].append(iou(inv_poly, src_quad))
            per_class[c]["current_inv_oracle"].append(iou(cur_poly, src_quad))

    out = {"n": 0, "per_class": {}}
    all_rob, all_repo, all_oinv, all_cur = [], [], [], []
    for c, d in per_class.items():
        rob = np.array(d["robust_fwd_iou"]); repo = np.array(d["repo_fwd_iou"])
        oinv = np.array(d["robust_inv_oracle"]); cur = np.array(d["current_inv_oracle"])
        all_rob.extend(rob); all_repo.extend(repo); all_oinv.extend(oinv); all_cur.extend(cur)
        out["per_class"][c] = {
            "n": int(len(rob)),
            "robust_fwd_iou_med": float(np.median(rob)),
            "repo_fwd_iou_med": float(np.median(repo)),
            "robust_fwd_below_0.5_pct": float(100 * (rob < 0.5).mean()),
            "repo_fwd_below_0.5_pct": float(100 * (repo < 0.5).mean()),
            "robust_inverse_oracle_med": float(np.median(oinv)),
            "robust_inverse_below_0.5_pct": float(100 * (oinv < 0.5).mean()),
            "current_inverse_oracle_med": float(np.median(cur)),
        }
        out["n"] += int(len(rob))
    all_rob = np.array(all_rob); all_repo = np.array(all_repo)
    all_oinv = np.array(all_oinv); all_cur = np.array(all_cur)
    out["all"] = {
        "n": int(len(all_rob)),
        "robust_fwd_iou_med": float(np.median(all_rob)),
        "repo_fwd_iou_med": float(np.median(all_repo)),
        "robust_fwd_below_0.5_pct": float(100 * (all_rob < 0.5).mean()),
        "repo_fwd_below_0.5_pct": float(100 * (all_repo < 0.5).mean()),
        "robust_inverse_oracle_med": float(np.median(all_oinv)),
        "robust_inverse_below_0.5_pct": float(100 * (all_oinv < 0.5).mean()),
        "current_inverse_oracle_med": float(np.median(all_cur)),
        "current_inverse_below_0.5_pct": float(100 * (all_cur < 0.5).mean()),
    }
    return out


if __name__ == "__main__":
    units = unit_tests()
    print("unit tests:", json.dumps(units, ensure_ascii=False, indent=1))
    full = full_val_stats()
    print("\nfull val GT stats:")
    print("ALL:", json.dumps(full["all"], ensure_ascii=False, indent=1))
    for c, v in full["per_class"].items():
        print(f"  {c:30s} n={v['n']:5d} robust_fwd={v['robust_fwd_iou_med']:.3f} "
              f"repo_fwd={v['repo_fwd_iou_med']:.3f} robust_inv_oracle={v['robust_inverse_oracle_med']:.3f} "
              f"current_inv={v['current_inverse_oracle_med']:.3f}")
    (OUT / "prototype_validation.json").write_text(
        json.dumps({"unit": units, "full_val": full}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("written", OUT / "prototype_validation.json")
