"""Layer C offline sweep: score threshold and per-patch poly NMS from Task1 predictions."""
from __future__ import annotations

import argparse
import json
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


def read_gt(gt_dir):
    gt = {c: defaultdict(list) for c in CLASSES}
    for f in Path(gt_dir).glob("*.txt"):
        patch = f.stem
        for ln in f.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = ln.split()
            if len(parts) < 9:
                continue
            try:
                coords = [float(v) for v in parts[:8]]
            except ValueError:
                continue
            c = parts[8]
            if c not in gt:
                continue
            diff = int(parts[9]) if len(parts) > 9 and parts[9].isdigit() else 0
            if not diff:
                gt[c][patch].append(np.array(coords, np.float32).reshape(4, 2))
    return gt


def read_pred(task1_dir):
    pred = {c: defaultdict(list) for c in CLASSES}
    for c in CLASSES:
        f = Path(task1_dir) / f"Task1_{c}.txt"
        if not f.exists():
            continue
        for ln in f.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = ln.split()
            if len(parts) < 10:
                continue
            pred[c][parts[0]].append((float(parts[1]),
                                      np.array([float(v) for v in parts[2:10]], np.float32).reshape(4, 2)))
    return pred


def voc_ap(dets, gts, npos, thr):
    if npos <= 0 or not dets:
        return 0.0
    dets = sorted(dets, key=lambda x: -x[0])
    used = {p: [False] * len(v) for p, v in gts.items()}
    tp = np.zeros(len(dets)); fp = np.zeros(len(dets))
    for i, (_, patch, c) in enumerate(dets):
        g = gts.get(patch, [])
        best, bj = 0.0, -1
        for j, gc in enumerate(g):
            if used[patch][j]:
                continue
            iou = poly_iou(c, gc)
            if iou > best:
                best, bj = iou, j
        if best >= thr and bj >= 0:
            tp[i] = 1; used[patch][bj] = True
        else:
            fp[i] = 1
    tpc = np.cumsum(tp); fpc = np.cumsum(fp)
    rec = tpc / max(npos, 1e-9); prec = tpc / np.maximum(tpc + fpc, 1e-9)
    ap = 0.0
    for t in np.linspace(0, 1, 11):
        p = prec[rec >= t]
        ap += float(np.max(p)) if p.size else 0.0
    return ap / 11.0


def apply_nms(items, thr):
    """items: list of (score, corners); keep highest, suppress IoU>=thr."""
    if thr is None:
        return items
    items = sorted(items, key=lambda x: -x[0])
    kept = []
    for s, c in items:
        ok = True
        for _, kc in kept:
            if poly_iou(c, kc) >= thr:
                ok = False
                break
        if ok:
            kept.append((s, c))
    return kept


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task1-dir", required=True)
    ap.add_argument("--gt-dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    gt = read_gt(args.gt_dir)
    pred = read_pred(args.task1_dir)
    npos = {c: sum(len(v) for v in gt[c].values()) for c in CLASSES}

    configs = []
    for score_thr in [0.05, 0.1, 0.2, 0.3, 0.5]:
        for nms_thr in [None, 0.1, 0.3, 0.5]:
            configs.append((score_thr, nms_thr))
    report = {"configs": [], "classes": {}}
    for score_thr, nms_thr in configs:
        per = {}
        aps50, aps75 = [], []
        for c in CLASSES:
            gts = {p: v for p, v in gt[c].items() if v}
            dets = []
            for patch, lst in pred[c].items():
                filt = [(s, q) for s, q in lst if s >= score_thr]
                filt = apply_nms(filt, nms_thr)
                for s, q in filt:
                    dets.append((s, patch, q))
            ap50 = voc_ap(dets, gts, npos[c], 0.5)
            ap75 = voc_ap(dets, gts, npos[c], 0.75)
            per[c] = {"ap50": ap50, "ap75": ap75, "n": len(dets)}
            aps50.append(ap50); aps75.append(ap75)
        row = {"score_thr": score_thr, "nms_thr": nms_thr,
               "mAP50": float(np.mean(aps50)), "mAP75": float(np.mean(aps75)),
               "per_class": per}
        report["configs"].append(row)
        print(f"score>={score_thr:.2f} nms={nms_thr} mAP50={row['mAP50']*100:6.2f} "
              f"mAP75={row['mAP75']*100:6.2f}", flush=True)
    # keep per-class for best mAP50
    best = max(report["configs"], key=lambda r: r["mAP50"])
    report["best"] = {"score_thr": best["score_thr"], "nms_thr": best["nms_thr"],
                      "mAP50": best["mAP50"], "mAP75": best["mAP75"]}
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"best: score>={best['score_thr']} nms={best['nms_thr']} "
          f"mAP50={best['mAP50']*100:.2f} mAP75={best['mAP75']*100:.2f}; wrote {args.out}")


if __name__ == "__main__":
    main()
