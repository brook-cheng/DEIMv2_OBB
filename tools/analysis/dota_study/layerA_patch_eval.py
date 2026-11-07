"""Layer A: patch-level diagnostic evaluation on DOTA-v1.5 val_1024.

Inputs:
  - Task1 predictions exported by dota15_task1_infer.py
  - patch-level GT labels (val_1024/labelTxt, DOTA 8-coordinate format)
Outputs:
  - per-class AP50/AP75 (VOC07 11-point), recall/FP stats
  - stratified recall by size / angle / aspect / density / border distance
  - duplicate-prediction and class-confusion stats
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

CLASSES = [
    "plane", "baseball-diamond", "bridge", "ground-track-field",
    "small-vehicle", "large-vehicle", "ship", "tennis-court",
    "basketball-court", "storage-tank", "soccer-ball-field", "roundabout",
    "harbor", "swimming-pool", "helicopter", "container-crane",
]


def load_classes(path: Path | None):
    if path is None:
        return CLASSES
    names = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return names


def read_gt(gt_dir: Path, classes):
    # per class: patch -> list of dict(corners, difficult)
    data = {c: defaultdict(list) for c in classes}
    difficult = Counter()
    for txt in sorted(gt_dir.glob("*.txt")):
        patch = txt.stem
        for ln in txt.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = ln.split()
            if len(parts) < 9:
                continue
            try:
                coords = [float(v) for v in parts[:8]]
            except ValueError:
                continue
            name = parts[8]
            if name not in data:
                continue
            diff = int(parts[9]) if len(parts) > 9 and parts[9].isdigit() else 0
            corners = np.array(coords, dtype=np.float32).reshape(4, 2)
            if diff:
                difficult[name] += 1
            data[name][patch].append({"corners": corners, "difficult": diff})
    return data, difficult


def read_pred(task1_dir: Path, classes):
    # per class: patch -> list of (score, corners)
    data = {c: defaultdict(list) for c in classes}
    total = 0
    for c in classes:
        f = task1_dir / f"Task1_{c}.txt"
        if not f.exists():
            continue
        for ln in f.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = ln.split()
            if len(parts) < 10:
                continue
            patch = parts[0]
            score = float(parts[1])
            corners = np.array([float(v) for v in parts[2:10]], dtype=np.float32).reshape(4, 2)
            data[c][patch].append((score, corners))
            total += 1
    return data, total


def poly_iou(a: np.ndarray, b: np.ndarray) -> float:
    area_a = abs(cv2.contourArea(a))
    area_b = abs(cv2.contourArea(b))
    if area_a <= 0 or area_b <= 0:
        return 0.0
    inter, _ = cv2.intersectConvexConvex(a, b)
    inter = max(float(inter), 0.0)
    return inter / (area_a + area_b - inter + 1e-9)


def box_geom(corners: np.ndarray):
    e1 = np.linalg.norm(corners[1] - corners[0])
    e2 = np.linalg.norm(corners[3] - corners[0])
    short, long = min(e1, e2), max(e1, e2)
    if e1 >= e2:
        v = corners[1] - corners[0]
    else:
        v = corners[3] - corners[0]
    angle = math.degrees(math.atan2(v[1], v[0])) % 180.0
    area = abs(cv2.contourArea(corners))
    return short, long, area, angle, long / max(short, 1e-9)


def voc_ap(dets, gts, npos, iou_thr, use_11pt=True):
    """dets: list of (score, patch, corners); gts: dict patch->list corners."""
    if npos <= 0 or not dets:
        return 0.0
    dets = sorted(dets, key=lambda x: -x[0])
    used = {p: [False] * len(v) for p, v in gts.items()}
    tp = np.zeros(len(dets), dtype=np.float32)
    fp = np.zeros(len(dets), dtype=np.float32)
    for i, (_, patch, corners) in enumerate(dets):
        g = gts.get(patch, [])
        best_iou, best_j = 0.0, -1
        for j, gc in enumerate(g):
            if used[patch][j]:
                continue
            iou = poly_iou(corners, gc)
            if iou > best_iou:
                best_iou, best_j = iou, j
        if best_iou >= iou_thr and best_j >= 0:
            tp[i] = 1.0
            used[patch][best_j] = True
        else:
            fp[i] = 1.0
    tp_c = np.cumsum(tp)
    fp_c = np.cumsum(fp)
    rec = tp_c / max(npos, 1e-9)
    prec = tp_c / np.maximum(tp_c + fp_c, 1e-9)
    if use_11pt:
        ap = 0.0
        for thr in np.linspace(0, 1, 11):
            p = prec[rec >= thr]
            ap += (np.max(p) if p.size else 0.0)
        return float(ap / 11.0)
    return float(ap)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task1-dir", required=True)
    ap.add_argument("--gt-dir", required=True)
    ap.add_argument("--classes-file", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--score-thr", type=float, default=0.05)
    args = ap.parse_args()

    classes = load_classes(Path(args.classes_file) if args.classes_file else None)
    gt, difficult = read_gt(Path(args.gt_dir), classes)
    pred, n_pred = read_pred(Path(args.task1_dir), classes)
    print(f"classes={len(classes)} preds={n_pred} patches_gt={len(next(iter(gt.values())))}")

    report = {"classes": {}, "buckets": {}, "duplicates": {}, "confusion": {}, "difficult": dict(difficult)}
    total_gt = 0
    total_pos = 0
    npos_total = 0
    for c in classes:
        gts = {p: [b["corners"] for b in v if not b["difficult"]] for p, v in gt[c].items()}
        gts = {p: v for p, v in gts.items() if v}
        npos = sum(len(v) for v in gts.values())
        npos_total += npos
        total_gt += sum(len(v) for v in gt[c].values())
        dets = [(s, p, q) for p, lst in pred[c].items() for s, q in lst if s >= args.score_thr]
        ap50 = voc_ap(dets, gts, npos, 0.5)
        ap75 = voc_ap(dets, gts, npos, 0.75)
        # matched / duplicate stats at IoU 0.5
        matched = 0
        match_count = Counter()
        cover_count = Counter()
        for p, lst in pred[c].items():
            gg = gts.get(p, [])
            used = [False] * len(gg)
            for s, q in sorted(lst, key=lambda x: -x[0]):
                if s < args.score_thr:
                    continue
                best_iou, best_j = 0.0, -1
                for j, gc in enumerate(gg):
                    iou = poly_iou(q, gc)
                    if iou > best_iou:
                        best_iou, best_j = iou, j
                if best_iou >= 0.5 and best_j >= 0:
                    cover_count[(p, best_j)] += 1
                if best_iou >= 0.5 and best_j >= 0 and not used[best_j]:
                    used[best_j] = True
                    match_count[(p, best_j)] += 1
        matched = sum(1 for v in match_count.values() if v > 0)
        dups = sum(max(v - 1, 0) for v in cover_count.values())
        report["classes"][c] = {
            "n_gt": npos, "n_gt_total": sum(len(v) for v in gt[c].values()),
            "n_pred": len(dets), "ap50": ap50, "ap75": ap75,
            "recall50": matched / max(npos, 1),
            "precision50": matched / max(len(dets), 1),
            "dups": dups, "dup_rate": dups / max(matched, 1),
        }
        # stratified recall by size/angle/aspect/border
        buckets = defaultdict(lambda: [0, 0])  # key -> [matched, total]
        for p, arr in gt[c].items():
            for b in arr:
                if b["difficult"]:
                    continue
                q = b["corners"]
                short, long, area, angle, aspect = box_geom(q)
                cx, cy = q[:, 0].mean(), q[:, 1].mean()
                border = min(cx, cy, 1024 - cx, 1024 - cy)
                keys = [
                    f"size:{'<16' if short < 16 else '16-32' if short < 32 else '32-96' if short < 96 else '>=96'}",
                    f"angle:{int(angle // 30) * 30}-{int(angle // 30) * 30 + 30}",
                    f"aspect:{'<1.5' if aspect < 1.5 else '1.5-3' if aspect < 3 else '>=3'}",
                    f"border:{'<32' if border < 32 else '32-96' if border < 96 else '>=96'}",
                ]
                for k in keys:
                    buckets[k][1] += 1
        for p, lst in pred[c].items():
            gg = gts.get(p, [])
            used = [False] * len(gg)
            for s, q in sorted(lst, key=lambda x: -x[0]):
                if s < args.score_thr:
                    continue
                best_iou, best_j = 0.0, -1
                for j, gc in enumerate(gg):
                    if used[j]:
                        continue
                    iou = poly_iou(q, gc)
                    if iou > best_iou:
                        best_iou, best_j = iou, j
                if best_iou >= 0.5 and best_j >= 0:
                    used[best_j] = True
                    qg = gg[best_j]
                    short, long, area, angle, aspect = box_geom(qg)
                    cx, cy = qg[:, 0].mean(), qg[:, 1].mean()
                    border = min(cx, cy, 1024 - cx, 1024 - cy)
                    keys = [
                        f"size:{'<16' if short < 16 else '16-32' if short < 32 else '32-96' if short < 96 else '>=96'}",
                        f"angle:{int(angle // 30) * 30}-{int(angle // 30) * 30 + 30}",
                        f"aspect:{'<1.5' if aspect < 1.5 else '1.5-3' if aspect < 3 else '>=3'}",
                        f"border:{'<32' if border < 32 else '32-96' if border < 96 else '>=96'}",
                    ]
                    for k in keys:
                        buckets[k][0] += 1
        report["buckets"][c] = {k: {"matched": v[0], "total": v[1], "recall": v[0] / max(v[1], 1)}
                                for k, v in sorted(buckets.items())}
        print(f"{c:22s} n_gt={npos:6d} AP50={ap50*100:6.2f} AP75={ap75*100:6.2f} "
              f"R50={matched/max(npos,1)*100:5.1f}% dup={dups}")

    report["summary"] = {"n_gt_total": total_gt, "n_gt_non_difficult": npos_total}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
