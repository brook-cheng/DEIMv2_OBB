"""Angle-branch and score-calibration diagnostics from exported Task1 predictions."""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

CLASSES = [
    "plane", "baseball-diamond", "bridge", "ground-track-field",
    "small-vehicle", "large-vehicle", "ship", "tennis-court",
    "basketball-court", "storage-tank", "soccer-ball-field", "roundabout",
    "harbor", "swimming-pool", "helicopter", "container-crane",
]


def poly_iou(a, b):
    aa = abs(cv2.contourArea(a)); ab = abs(cv2.contourArea(b))
    if aa <= 0 or ab <= 0:
        return 0.0
    inter, _ = cv2.intersectConvexConvex(a, b)
    return max(float(inter), 0.0) / (aa + ab - max(float(inter), 0.0) + 1e-9)


def geom(corners):
    e1 = np.linalg.norm(corners[1] - corners[0])
    e2 = np.linalg.norm(corners[3] - corners[0])
    short, long = min(e1, e2), max(e1, e2)
    v = corners[1] - corners[0] if e1 >= e2 else corners[3] - corners[0]
    ang = math.degrees(math.atan2(v[1], v[0])) % 180.0
    return short, long, ang, long / max(short, 1e-9)


def read_gt(path):
    out = []
    for ln in Path(path).read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = ln.split()
        if len(parts) < 9:
            continue
        try:
            coords = [float(v) for v in parts[:8]]
        except ValueError:
            continue
        diff = int(parts[9]) if len(parts) > 9 and parts[9].isdigit() else 0
        out.append((np.array(coords, np.float32).reshape(4, 2), parts[8], diff))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task1-dir", required=True)
    ap.add_argument("--gt-dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    gt = defaultdict(list)
    for f in Path(args.gt_dir).glob("*.txt"):
        for c, cls, diff in read_gt(f):
            if not diff:
                gt[f.stem].append((c, cls))
    pred = defaultdict(list)
    for c in CLASSES:
        f = Path(args.task1_dir) / f"Task1_{c}.txt"
        if not f.exists():
            continue
        for ln in f.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = ln.split()
            if len(parts) < 10:
                continue
            pred[parts[0]].append((c, float(parts[1]),
                                   np.array([float(v) for v in parts[2:10]], np.float32).reshape(4, 2)))

    stats = defaultdict(lambda: {"n_matched": 0, "angle_err": [], "iou": [], "scores": [],
                                 "center_err": [], "size_ratio": [], "flip": 0})
    calib = {c: [] for c in CLASSES}
    for patch, gts in gt.items():
        plist = pred.get(patch, [])
        used = [False] * len(plist)
        for gc, cls in gts:
            best, bj = 0.0, -1
            for j, (pc, s, c) in enumerate(plist):
                if pc != cls or used[j]:
                    continue
                iou = poly_iou(c, gc)
                if iou > best:
                    best, bj = iou, j
            if best < 0.5 or bj < 0:
                continue
            used[bj] = True
            pc, s, c = plist[bj]
            gs, gl, ga, _ = geom(gc)
            ps, pl, pa, _ = geom(c)
            derr = abs((pa - ga + 90) % 180 - 90)
            gctr = gc.mean(0); pctr = c.mean(0)
            ctr = float(np.linalg.norm(gctr - pctr) / max(gs, 1e-6))
            ratio = float(pl / max(gl, 1e-9))
            st = stats[cls]
            st["n_matched"] += 1
            st["angle_err"].append(derr)
            st["iou"].append(best)
            st["scores"].append(s)
            st["center_err"].append(ctr)
            st["size_ratio"].append(ratio)
            if derr > 30:
                st["flip"] += 1
            calib[cls].append((s, best))

    out = {"classes": {}}
    for c, st in stats.items():
        n = st["n_matched"]
        if not n:
            continue
        out["classes"][c] = {
            "n_matched": n,
            "angle_mae": float(np.mean(st["angle_err"])),
            "angle_p90": float(np.percentile(st["angle_err"], 90)),
            "flip_rate": st["flip"] / n,
            "iou_mean": float(np.mean(st["iou"])),
            "center_err": float(np.mean(st["center_err"])),
            "size_ratio_mean": float(np.mean(st["size_ratio"])),
            "score_mean": float(np.mean(st["scores"])),
        }
    # score calibration: bin matched predictions by score, report precision@0.5 and mean IoU
    cal = {}
    for c, arr in calib.items():
        if not arr:
            continue
        arr = np.array(arr)
        bins = [(0.05, 0.2), (0.2, 0.5), (0.5, 0.8), (0.8, 0.95), (0.95, 1.01)]
        rows = []
        for lo, hi in bins:
            m = (arr[:, 0] >= lo) & (arr[:, 0] < hi)
            rows.append({"bin": f"{lo:.2f}-{hi:.2f}", "n": int(m.sum()),
                         "precision_at_0.5": float((arr[m, 1] >= 0.5).mean()) if m.sum() else None,
                         "mean_iou": float(arr[m, 1].mean()) if m.sum() else None})
        cal[c] = rows
    out["calibration"] = cal
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print("classes:", len(out["classes"]))
    for c, r in sorted(out["classes"].items(), key=lambda kv: kv[1]["angle_mae"], reverse=True):
        print(f"{c:22s} n={r['n_matched']:5d} angle_mae={r['angle_mae']:6.2f} p90={r['angle_p90']:6.1f} "
              f"flip={r['flip_rate']*100:5.1f}% iou={r['iou_mean']:.3f} ctr_err={r['center_err']:.2f} "
              f"size_ratio={r['size_ratio_mean']:.2f} score={r['score_mean']:.3f}")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
