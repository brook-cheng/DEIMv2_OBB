"""Error taxonomy from saved per-layer predictions: no candidate / class error / localization error / TP."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

REPO = os.environ.get("DEIM_REPO", "/home/cx/cx_dir/projects/deimv2_daod")
sys.path.insert(0, REPO)
from engine.deim.obb_geometry import xywhr_to_xyxyxyxy  # noqa: E402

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
        if diff:
            continue
        out.append({"corners": np.array(coords, np.float32).reshape(4, 2), "cls": parts[8]})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe-dir", required=True)
    ap.add_argument("--gt-dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    probe = Path(args.probe_dir) / "layer_preds"
    files = sorted(probe.glob("batch_*.npz"))
    # build patch -> npz + index
    index = {}
    for f in files:
        d = np.load(f)
        for i, p in enumerate(d["patch"]):
            index[str(p)] = (f, i)
    print(f"patches indexed={len(index)}", flush=True)

    stats = defaultdict(lambda: defaultdict(lambda: {"tp": 0, "class_err": 0, "loc_err": 0, "no_cand": 0}))
    # stats[class][layer][...]
    gate = defaultdict(int)
    for k, (f, idx) in index.items():
        gts = read_gt(Path(args.gt_dir) / (k + ".txt"))
        if not gts:
            continue
        d = np.load(f)
        L = d["boxes"].shape[0]
        for li in range(L):
            boxes = torch.tensor(d["boxes"][li, idx], dtype=torch.float32)
            corners = xywhr_to_xyxyxyxy(boxes).numpy()
            labels = d["labels"][li, idx]
            scores = d["scores"][li, idx]
            qctr = corners.mean(1)
            qr = np.linalg.norm(corners - qctr[:, None, :], axis=2).max(1)
            for gt in gts:
                c = gt["cls"]
                ci = CLASSES.index(c)
                gc = gt["corners"]
                gctr = gc.mean(0); gr = np.linalg.norm(gc - gctr, axis=1).max()
                cand = np.where(np.linalg.norm(qctr - gctr, axis=1) <= gr + qr)[0]
                same_best = 0.0
                any_best = 0.0
                any_cls = -1
                for j in cand:
                    iou = poly_iou(corners[j], gc)
                    if iou > any_best:
                        any_best, any_cls = iou, int(labels[j])
                    if int(labels[j]) == ci and iou > same_best:
                        same_best = iou
                rec = stats[c][li]
                if same_best >= 0.5:
                    rec["tp"] += 1
                elif any_best >= 0.5:
                    rec["class_err"] += 1
                elif any_best >= 0.1:
                    rec["loc_err"] += 1
                else:
                    rec["no_cand"] += 1
        # progress omitted

    out = {"classes": {}}
    for c, layers in stats.items():
        out["classes"][c] = {}
        for li, r in layers.items():
            n = sum(r.values())
            out["classes"][c][str(li)] = {k: (v / n if n else 0) for k, v in r.items()} | {"n": n}
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
