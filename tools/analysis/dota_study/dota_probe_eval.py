"""Evaluate per-decoder-layer predictions and query coverage collected by dota_probe_layers.py."""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
import sys

REPO = __import__("os").environ.get("DEIM_REPO", "/home/cx/cx_dir/projects/deimv2_daod")
sys.path.insert(0, REPO)
from engine.deim.obb_geometry import xywhr_to_xyxyxyxy  # noqa: E402

CLASSES = [
    "plane", "baseball-diamond", "bridge", "ground-track-field",
    "small-vehicle", "large-vehicle", "ship", "tennis-court",
    "basketball-court", "storage-tank", "soccer-ball-field", "roundabout",
    "harbor", "swimming-pool", "helicopter", "container-crane",
]


def read_gt(gt_dir: Path):
    gt = {c: defaultdict(list) for c in CLASSES}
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
            if name not in gt:
                continue
            diff = int(parts[9]) if len(parts) > 9 and parts[9].isdigit() else 0
            if diff:
                continue
            gt[name][patch].append(np.array(coords, dtype=np.float32).reshape(4, 2))
    return gt


def poly_iou(a, b):
    aa = abs(cv2.contourArea(a)); ab = abs(cv2.contourArea(b))
    if aa <= 0 or ab <= 0:
        return 0.0
    inter, _ = cv2.intersectConvexConvex(a, b)
    return max(float(inter), 0.0) / (aa + ab - max(float(inter), 0.0) + 1e-9)


def voc_ap(dets, gts, npos, iou_thr):
    if npos <= 0 or not dets:
        return 0.0
    dets = sorted(dets, key=lambda x: -x[0])
    used = {p: [False] * len(v) for p, v in gts.items()}
    tp = np.zeros(len(dets), np.float32); fp = np.zeros(len(dets), np.float32)
    for i, (_, patch, corners) in enumerate(dets):
        g = gts.get(patch, [])
        best, bj = 0.0, -1
        for j, gc in enumerate(g):
            if used[patch][j]:
                continue
            iou = poly_iou(corners, gc)
            if iou > best:
                best, bj = iou, j
        if best >= iou_thr and bj >= 0:
            tp[i] = 1; used[patch][bj] = True
        else:
            fp[i] = 1
    tpc = np.cumsum(tp); fpc = np.cumsum(fp)
    rec = tpc / max(npos, 1e-9)
    prec = tpc / np.maximum(tpc + fpc, 1e-9)
    ap = 0.0
    for thr in np.linspace(0, 1, 11):
        p = prec[rec >= thr]
        ap += float(np.max(p)) if p.size else 0.0
    return ap / 11.0


def load_layer_preds(pred_dir: Path):
    arrays = {"boxes": [], "scores": [], "labels": [], "patch": []}
    for f in sorted(pred_dir.glob("batch_*.npz")):
        d = np.load(f)
        for k in ("boxes", "scores", "labels"):
            arrays[k].append(d[k])
        arrays["patch"].extend([str(x) for x in d["patch"]])
    out = {}
    for k in ("boxes", "scores", "labels"):
        out[k] = np.concatenate(arrays[k], axis=1)  # [L, N, ...]
    out["patch"] = np.array(arrays["patch"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe-dir", required=True)
    ap.add_argument("--gt-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--score-thr", type=float, default=0.05)
    args = ap.parse_args()
    probe = Path(args.probe_dir)
    gt = read_gt(Path(args.gt_dir))
    npos = {c: sum(len(v) for v in gt[c].values()) for c in CLASSES}
    pred = load_layer_preds(probe / "layer_preds")
    L, N, K = pred["scores"].shape
    print(f"layers={L} patches={N} topk={K}", flush=True)

    report = {"layers": L, "classes": {}, "layer_mAP50": {}, "layer_mAP75": {},
              "coverage": {}, "duplicates": {}}
    boxes = torch.tensor(pred["boxes"], dtype=torch.float32)  # [L,N,K,5]
    for l in range(L):
        corners = xywhr_to_xyxyxyxy(boxes[l]).numpy()  # [N,K,4,2]
        layer_res = {}
        for ci, c in enumerate(CLASSES):
            gts = {p: v for p, v in gt[c].items() if v}
            dets = []
            for ni, patch in enumerate(pred["patch"]):
                mask = (pred["labels"][l, ni] == ci) & (pred["scores"][l, ni] >= args.score_thr)
                for k in np.where(mask)[0]:
                    dets.append((float(pred["scores"][l, ni, k]), patch, corners[ni, k]))
            ap50 = voc_ap(dets, gts, npos[c], 0.5)
            ap75 = voc_ap(dets, gts, npos[c], 0.75)
            layer_res[c] = {"ap50": ap50, "ap75": ap75, "n_pred": len(dets)}
        report["classes"][str(l)] = layer_res
        report["layer_mAP50"][str(l)] = float(np.mean([layer_res[c]["ap50"] for c in CLASSES]))
        report["layer_mAP75"][str(l)] = float(np.mean([layer_res[c]["ap75"] for c in CLASSES]))
        print(f"layer {l}: mAP50={report['layer_mAP50'][str(l)]*100:.2f} "
              f"mAP75={report['layer_mAP75'][str(l)]*100:.2f}", flush=True)

    # coverage stats
    cov = np.load(probe / "coverage.npz")
    li = cov["layer_iou"]  # [G, L]
    cls = cov["cls"]; short = cov["short"]; aspect = cov["aspect"]; dup = cov["dup50"]
    diff = cov["difficult"]
    mask = diff == 0
    li = li[mask]; cls = cls[mask]; short = short[mask]; aspect = aspect[mask]; dup = dup[mask]
    layers = li.shape[1]

    def size_bucket(s):
        return "<16" if s < 16 else "16-32" if s < 32 else "32-96" if s < 96 else ">=96"

    def asp_bucket(a):
        return "<1.5" if a < 1.5 else "1.5-3" if a < 3 else ">=3"

    def summarize(groups, li_sub):
        out = {}
        for key in sorted(set(groups)):
            m = np.array([g == key for g in groups])
            v = li_sub[m]
            out[key] = {
                "n": int(m.sum()),
                "mean_iou": float(v.mean()),
                "cov50": float((v >= 0.5).mean()),
                "layer_mean_iou": [float(v[:, j].mean()) for j in range(v.shape[1])],
            }
        return out

    report["coverage"] = {
        "overall": summarize(np.array(["all"] * len(cls)), li),
        "by_class": summarize(cls, li),
        "by_size": summarize(np.array([size_bucket(s) for s in short]), li),
        "by_aspect": summarize(np.array([asp_bucket(a) for a in aspect]), li),
    }
    # layer improvement/degradation
    imp = {}
    for l in range(1, layers):
        d = li[:, l] - li[:, l - 1]
        imp[str(l)] = {
            "mean_delta": float(d.mean()),
            "frac_improved": float((d > 1e-6).mean()),
            "frac_degraded": float((d < -1e-6).mean()),
            "frac_unchanged": float((np.abs(d) <= 1e-6).mean()),
            "by_class": {c: {"mean_delta": float(d[cls == c].mean()),
                             "frac_improved": float((d[cls == c] > 1e-6).mean())}
                         for c in CLASSES if (cls == c).any()},
        }
    report["layer_improvement"] = imp
    # duplicates
    report["duplicates"] = {
        "overall": {"mean": float(dup.mean()), "frac_gt_with_dup": float((dup > 1).mean())},
        "by_class": {c: {"mean": float(dup[cls == c].mean()),
                         "frac_gt_with_dup": float((dup[cls == c] > 1).mean())}
                     for c in CLASSES if (cls == c).any()},
    }
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
