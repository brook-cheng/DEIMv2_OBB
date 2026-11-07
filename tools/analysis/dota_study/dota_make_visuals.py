"""Generate DOTA diagnostic visualizations: error panels and per-layer refinement overlays."""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

REPO = os.environ.get("DEIM_REPO", "/home/cx/cx_dir/projects/deimv2_daod")
sys.path.insert(0, REPO)
from engine.deim.obb_geometry import xywhr_to_xyxyxyxy  # noqa: E402

PRIORITY = ["small-vehicle", "container-crane", "ship", "bridge", "basketball-court",
            "helicopter", "storage-tank", "roundabout", "swimming-pool", "plane"]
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
        out.append({"corners": np.array(coords, np.float32).reshape(4, 2),
                    "cls": parts[8], "difficult": diff})
    return out


def read_pred(task1_dir, classes):
    pred = defaultdict(lambda: defaultdict(list))  # patch -> cls -> [(score,corners)]
    for c in classes:
        f = Path(task1_dir) / f"Task1_{c}.txt"
        if not f.exists():
            continue
        for ln in f.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = ln.split()
            if len(parts) < 10:
                continue
            pred[parts[0]][c].append((float(parts[1]),
                                      np.array([float(v) for v in parts[2:10]], np.float32).reshape(4, 2)))
    return pred


def draw_panel(img, gts, preds, gt_cls, title, path, matched_ids=None):
    vis = img.copy()
    matched_ids = matched_ids or set()
    for gi, g in enumerate(gts):
        if g["difficult"]:
            continue
        col = (0, 220, 0) if g["cls"] == gt_cls else (0, 150, 0)
        cv2.polylines(vis, [g["corners"].astype(np.int32)], True, col, 2)
        if g["cls"] == gt_cls:
            cv2.putText(vis, "GT", tuple(g["corners"].mean(0).astype(int)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 220, 0), 2)
    for i, (s, c) in enumerate(preds):
        col = (255, 120, 0) if i in matched_ids else (0, 0, 255)
        cv2.polylines(vis, [c.astype(np.int32)], True, col, 2)
        cv2.putText(vis, f"{s:.2f}", tuple(c.mean(0).astype(int)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, col, 1)
    cv2.rectangle(vis, (0, 0), (vis.shape[1], 32), (0, 0, 0), -1)
    cv2.putText(vis, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), vis)
    return vis


def pick_cases(gt, pred, cls, n_fp=1, n_fn=1, n_tp=2):
    cases = {"TP": [], "FP": [], "FN": []}
    for patch, gts in gt.items():
        if len(cases["TP"]) >= n_tp and len(cases["FN"]) >= n_fn:
            break
        target = [g for g in gts if g["cls"] == cls and not g["difficult"]]
        if not target:
            continue
        preds = pred.get(patch, {}).get(cls, [])
        for g in target:
            best = max((poly_iou(c, g["corners"]) for _, c in preds), default=0.0)
            if best >= 0.5 and len(cases["TP"]) < n_tp:
                cases["TP"].append((patch, g, preds))
            elif best < 0.5 and len(cases["FN"]) < n_fn:
                cases["FN"].append((patch, g, preds))
        if len(cases["TP"]) >= n_tp and len(cases["FN"]) >= n_fn:
            break
    # FP: highest-score unmatched prediction of this class
    fp_candidates = []
    for patch, bycls in pred.items():
        for s, c in bycls.get(cls, []):
            if s < 0.3:
                continue
            gts = gt.get(patch, [])
            best = max((poly_iou(c, g["corners"]) for g in gts if g["cls"] == cls), default=0.0)
            if best < 0.5:
                fp_candidates.append((s, patch, c))
                break
        if len(fp_candidates) >= n_fp:
            break
    cases["FP"] = fp_candidates
    return cases


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task1-dir", required=True)
    ap.add_argument("--gt-dir", required=True)
    ap.add_argument("--img-dir", required=True)
    ap.add_argument("--probe-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    out = Path(args.out_dir)
    (out / "errors").mkdir(parents=True, exist_ok=True)
    (out / "refine").mkdir(parents=True, exist_ok=True)
    gt = {}
    for f in Path(args.gt_dir).glob("*.txt"):
        gt[f.stem] = read_gt(f)
    pred = read_pred(args.task1_dir, CLASSES)
    print(f"gt patches={len(gt)} pred patches={len(pred)}", flush=True)

    summary = {"error_cases": [], "refine_cases": []}
    selected = []
    for cls in PRIORITY:
        cases = pick_cases(gt, pred, cls)
        # TP panels
        for idx, (patch, g, preds) in enumerate(cases["TP"]):
            img = cv2.imread(str(Path(args.img_dir) / f"{patch}.png"))
            if img is None:
                continue
            matched = set()
            for i, (s, c) in enumerate(preds):
                if poly_iou(c, g["corners"]) >= 0.5:
                    matched.add(i)
            path = out / "errors" / f"{cls}_TP_{patch}.png"
            draw_panel(img, gt[patch], preds, cls, f"{cls} TP  {patch}", path, matched)
            summary["error_cases"].append({"class": cls, "type": "TP", "patch": patch, "path": str(path)})
            if idx == 0:
                selected.append((cls, patch, g))
        # FN panels
        for patch, g, preds in cases["FN"]:
            img = cv2.imread(str(Path(args.img_dir) / f"{patch}.png"))
            if img is None:
                continue
            path = out / "errors" / f"{cls}_FN_{patch}.png"
            draw_panel(img, gt[patch], preds, cls, f"{cls} FN (missed)  {patch}", path)
            summary["error_cases"].append({"class": cls, "type": "FN", "patch": patch, "path": str(path)})
        # FP panel
        for s, patch, c in cases["FP"]:
            img = cv2.imread(str(Path(args.img_dir) / f"{patch}.png"))
            if img is None:
                continue
            path = out / "errors" / f"{cls}_FP_{patch}.png"
            draw_panel(img, gt.get(patch, []), pred.get(patch, {}).get(cls, []), cls,
                       f"{cls} FP  {patch}  score={s:.2f}", path)
            summary["error_cases"].append({"class": cls, "type": "FP", "patch": patch, "path": str(path)})

    # refinement overlays for selected TP cases
    npz_files = sorted((Path(args.probe_dir) / "layer_preds").glob("batch_*.npz"))
    patch_to_npz = {}
    for f in npz_files:
        d = np.load(f)
        for p in d["patch"]:
            patch_to_npz[str(p)] = f
    colors = [(255, 0, 0), (255, 128, 0), (255, 255, 0), (0, 220, 0), (0, 128, 255), (128, 0, 255)]
    for cls, patch, g in selected:
        f = patch_to_npz.get(patch)
        if f is None:
            continue
        d = np.load(f)
        idx = list(map(str, d["patch"])).index(patch)
        img = cv2.imread(str(Path(args.img_dir) / f"{patch}.png"))
        if img is None:
            continue
        vis = img.copy()
        layers = d["boxes"].shape[0]
        line = []
        for l in range(layers):
            boxes = torch.tensor(d["boxes"][l, idx], dtype=torch.float32)
            corners = xywhr_to_xyxyxyxy(boxes).numpy()
            best_iou, best = 0.0, None
            for k in range(corners.shape[0]):
                iou = poly_iou(corners[k], g["corners"])
                if iou > best_iou:
                    best_iou, best = iou, corners[k]
            if best is not None:
                cv2.polylines(vis, [best.astype(np.int32)], True, colors[l % len(colors)], 2)
                cv2.putText(vis, f"L{l}:{best_iou:.2f}", (10, 45 + l * 22),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, colors[l % len(colors)], 2)
        cv2.polylines(vis, [g["corners"].astype(np.int32)], True, (0, 255, 0), 3)
        cv2.putText(vis, f"GT  {cls}", tuple(g["corners"].mean(0).astype(int)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        path = out / "refine" / f"{cls}_{patch}.png"
        cv2.imwrite(str(path), vis)
        summary["refine_cases"].append({"class": cls, "patch": patch, "path": str(path)})

    (out / "visual_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {len(summary['error_cases'])} error panels, {len(summary['refine_cases'])} refine overlays -> {out}")


if __name__ == "__main__":
    main()
