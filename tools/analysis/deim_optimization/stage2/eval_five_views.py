#!/usr/bin/env python3
"""Stage-2: evaluate DEIM-L-1280 on full jyz/val in FIVE coordinate/model views.

Predictions were produced once and saved in network (1280) space
(preds/preds_val.jsonl). Views:

  D1_net          network space, GT = training-style refit to 1280  (what the model was trained/evaluated on)
  D1_exact        network space, GT = exact anisotropically scaled quad (geometrically correct target)
  D2a_current     source space, predictions mapped by CURRENT postprocessor (cx/w*W/1280, cy/h*H/1280, theta kept)
  D2b_candidate   source space, predictions mapped by corner-inverse + repo re-fit (naive candidate)
  D2c_properfit   source space, predictions mapped by corner-inverse + proper least-squares rectangle fit

Metrics: OBB polygon IoU, COCO-style AP50/75/50-95 per class and mAP, P/R at 0.25/0.5,
matched-pair geometry (angle/center/area).
"""
from __future__ import annotations
from pathlib import Path as _Path
_PROJ = _Path(__file__).resolve().parents[4]
OUT_ROOT = _PROJ / 'out' / 'deim_optimization' / 'stage2'

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
DATA = Path("/mnt/d/project_data/model_test/deimv2_obb_train_data/jyz")
GEOM = Path("/mnt/d/cx/projects/01_DigitalSurveryCv2D/code/dl_momvc_v2/third_party/deimv2_obb")
sys.path.insert(0, str(GEOM))
from engine.deim.obb_geometry import xywhr_to_xyxyxyxy, xyxyxyxy_to_xywhr  # noqa: E402

IOU_THRS = np.arange(0.5, 1.0, 0.05)
REC_THRS = np.linspace(0, 1, 101)
DST = 1280.0
VIEWS = ["D1_net", "D1_exact", "D2a_current", "D2b_candidate", "D2c_properfit"]


def load_classes():
    return [c.strip() for c in (DATA / "classes_merged.txt").read_text(encoding="utf-8").splitlines() if c.strip()]


def load_preds(path: Path):
    recs = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            recs[r["image"]] = r
    return recs


def parse_label_file(p: Path, w: float, h: float):
    out = []
    for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = ln.split()
        if len(parts) < 9:
            continue
        try:
            cls = int(parts[0])
            v = [float(x) for x in parts[1:9]]
        except ValueError:
            continue
        poly = np.array([[v[0] * w, v[1] * h], [v[2] * w, v[3] * h],
                         [v[4] * w, v[5] * h], [v[6] * w, v[7] * h]], dtype=np.float64)
        out.append((cls, poly))
    return out


def hull(poly: np.ndarray) -> np.ndarray:
    return cv2.convexHull(poly.astype(np.float32)).reshape(-1, 2).astype(np.float64)


def poly_iou(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape[0] < 3 or b.shape[0] < 3:
        return 0.0
    aa = abs(cv2.contourArea(a.astype(np.float32)))
    ab = abs(cv2.contourArea(b.astype(np.float32)))
    if aa <= 0 or ab <= 0:
        return 0.0
    inter, _ = cv2.intersectConvexConvex(a.astype(np.float32), b.astype(np.float32))
    u = aa + ab - float(inter)
    return float(inter) / u if u > 0 else 0.0


def box_to_poly(box_xywhr) -> np.ndarray:
    t = torch.tensor(np.asarray(box_xywhr, dtype=np.float64).reshape(1, 5))
    return xywhr_to_xyxyxyxy(t)[0].numpy()


def poly_to_box(poly: np.ndarray) -> np.ndarray:
    t = torch.tensor(np.asarray(poly, dtype=np.float64).reshape(1, 4, 2))
    return xyxyxyxy_to_xywhr(t)[0].numpy()


def best_rect_quad(quad: np.ndarray) -> np.ndarray:
    """Closed-form minimum sum-of-squared-corner-distance rectangle for a cyclic quad.

    Corners of a parallelogram centered at c are c + s1*v1 + s2*v2 (signs). A rectangle
    c + s1*u + s2*v with u ⊥ v minimizes 4(||u-v1||^2 + ||v-v2||^2), which reduces to
    maximizing (v1·e)^2 + (v2·f)^2 over orientation e=(cos,sin), f=(-sin,cos).
    That objective equals const + amplitude*cos(2φ - ψ); solved in closed form.
    """
    c = quad.mean(axis=0)
    v1 = (quad[1] - quad[0]) / 2.0
    v2 = (quad[3] - quad[0]) / 2.0
    a1, b1 = v1
    a2, b2 = v2
    A = a1 * a1 + b2 * b2
    B = b1 * b1 + a2 * a2
    C = a1 * b1 - a2 * b2
    phi = 0.5 * math.atan2(C, (A - B) / 2.0)
    e = np.array([math.cos(phi), math.sin(phi)])
    f = np.array([-math.sin(phi), math.cos(phi)])
    u = v1.dot(e) * e
    v = v2.dot(f) * f
    return np.array([c + u + v, c + u - v, c - u - v, c - u + v])


def angle_dist_deg(a, b):
    d = abs(((a - b) + math.pi / 2) % math.pi - math.pi / 2)
    return math.degrees(d)


def build_gts(gt_src: list, view: str, sx: float, sy: float):
    gts = []
    for cls, poly in gt_src:
        if view == "D1_net":
            net = poly.copy()
            net[:, 0] *= sx
            net[:, 1] *= sy
            gts.append((cls, hull(box_to_poly(poly_to_box(net)))))
        elif view == "D1_exact":
            net = poly.copy()
            net[:, 0] *= sx
            net[:, 1] *= sy
            gts.append((cls, hull(net)))
        else:
            gts.append((cls, hull(poly)))
    return gts


def map_det(box, view: str, w: float, h: float) -> np.ndarray:
    sx, sy = DST / w, DST / h
    if view == "D1_net" or view == "D1_exact":
        return box_to_poly(box)
    if view == "D2a_current":
        cx, cy, bw, bh, th = box
        return box_to_poly([cx * w / DST, cy * h / DST, bw * w / DST, bh * h / DST, th])
    net = box_to_poly(box)
    src = net.copy()
    src[:, 0] /= sx
    src[:, 1] /= sy
    if view == "D2b_candidate":
        return box_to_poly(poly_to_box(src))
    if view == "D2c_properfit":
        return best_rect_quad(src)
    raise ValueError(view)


def compute_ap_for_class(dets, gts_by_img, npos):
    ap = {}
    for thr in IOU_THRS:
        matched = defaultdict(set)
        tp = np.zeros(len(dets), dtype=np.float64)
        for i, (img, _sc, poly) in enumerate(dets):
            best, best_j = 0.0, -1
            for j, gt in enumerate(gts_by_img.get(img, [])):
                if j in matched[img]:
                    continue
                v = poly_iou(poly, gt)
                if v > best:
                    best, best_j = v, j
            if best >= thr and best_j >= 0:
                tp[i] = 1.0
                matched[img].add(best_j)
        if len(dets) == 0 or npos == 0:
            ap[round(float(thr), 2)] = float("nan")
            continue
        ctp = np.cumsum(tp)
        cfp = np.cumsum(1 - tp)
        rec = ctp / npos
        prec = ctp / np.maximum(ctp + cfp, 1e-9)
        prec_i = np.zeros(len(REC_THRS))
        for k, r in enumerate(REC_THRS):
            mask = rec >= r
            prec_i[k] = prec[mask].max() if mask.any() else 0.0
        ap[round(float(thr), 2)] = float(prec_i.mean())
    return ap


def pr_at_threshold(dets, gts_by_img, npos, score_thr, iou_thr=0.5):
    sel = [(img, sc, p) for img, sc, p in dets if sc >= score_thr]
    matched = defaultdict(set)
    tp = 0
    for img, _sc, poly in sel:
        best, best_j = 0.0, -1
        for j, gt in enumerate(gts_by_img.get(img, [])):
            if j in matched[img]:
                continue
            v = poly_iou(poly, gt)
            if v > best:
                best, best_j = v, j
        if best >= iou_thr and best_j >= 0:
            tp += 1
            matched[img].add(best_j)
    fp = len(sel) - tp
    fn = npos - tp
    prec = tp / len(sel) if sel else 0.0
    rec = tp / npos if npos else 0.0
    return {"n_pred": len(sel), "tp": tp, "fp": fp, "fn": fn,
            "precision": prec, "recall": rec,
            "f1": 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0}


def geometry_stats(dets, gts_by_img):
    matched = defaultdict(set)
    rows = []
    for img, sc, poly in dets:
        best, best_j = 0.0, -1
        for j, gt in enumerate(gts_by_img.get(img, [])):
            if j in matched[img]:
                continue
            v = poly_iou(poly, gt)
            if v > best:
                best, best_j = v, j
        if best < 0.5 or best_j < 0:
            continue
        matched[img].add(best_j)
        gt = gts_by_img[img][best_j]
        d = poly_to_box(poly)
        g = poly_to_box(gt)
        dc = np.array([d[0], d[1]])
        gc = np.array([g[0], g[1]])
        area = max(1e-9, d[2] * d[3])
        rows.append({
            "iou": best,
            "angle_err_deg": angle_dist_deg(float(d[4]), float(g[4])),
            "center_err_px": float(np.linalg.norm(dc - gc)),
            "center_err_norm": float(np.linalg.norm(dc - gc) / math.sqrt(area)),
            "area_ratio": float((d[2] * d[3]) / (g[2] * g[3])),
        })
    if not rows:
        return {"n": 0}
    out = {"n": len(rows)}
    for k in ["iou", "angle_err_deg", "center_err_px", "center_err_norm", "area_ratio"]:
        v = np.array([r[k] for r in rows])
        out[k] = {"median": float(np.median(v)), "p05": float(np.percentile(v, 5)),
                  "p95": float(np.percentile(v, 95))}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", default=str(OUT_ROOT / "preds" / "preds_val.jsonl"))
    ap.add_argument("--out", default=str(OUT_ROOT / "eval5"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    classes = load_classes()
    preds = load_preds(Path(a.preds))
    gt_cache = {}
    missing = 0
    for name, rec in preds.items():
        lp = DATA / "labels/val" / (Path(name).stem + ".txt")
        if not lp.exists():
            missing += 1
            gt_cache[name] = []
            continue
        gt_cache[name] = parse_label_file(lp, rec["src_w"], rec["src_h"])
    print(f"images={len(preds)}, missing labels={missing}")

    view_dets = {v: defaultdict(list) for v in VIEWS}
    view_gts = {v: defaultdict(lambda: defaultdict(list)) for v in VIEWS}
    for name, rec in preds.items():
        w, h = float(rec["src_w"]), float(rec["src_h"])
        sx, sy = DST / w, DST / h
        for v in VIEWS:
            gts = build_gts(gt_cache[name], v, sx, sy)
            for cls, poly in gts:
                view_gts[v][cls][name].append(poly)
            for lab, box, sc in zip(rec["labels"], rec["boxes"], rec["scores"]):
                if sc < 1e-6:
                    continue
                view_dets[v][lab].append((name, float(sc), hull(map_det(box, v, w, h))))

    summary = {"images": len(preds), "missing_labels": missing,
               "iou_thrs": [float(t) for t in IOU_THRS], "views": {}}
    per_class_rows = []
    for v in VIEWS:
        cls_results = {}
        ap50_all, ap75_all, ap5095_all = [], [], []
        for ci, cname in enumerate(classes):
            gts_by_img = {img: polys for img, polys in view_gts[v][ci].items()}
            npos = sum(len(x) for x in gts_by_img.values())
            dets = sorted(view_dets[v].get(ci, []), key=lambda x: -x[1])
            apd = compute_ap_for_class(dets, gts_by_img, npos)
            vals = [apd[k] for k in sorted(apd)]
            ap50 = apd.get(0.5, float("nan"))
            ap75 = apd.get(0.75, float("nan"))
            ap5095 = float(np.nanmean(vals)) if vals else float("nan")
            pr25 = pr_at_threshold(dets, gts_by_img, npos, 0.25)
            pr50 = pr_at_threshold(dets, gts_by_img, npos, 0.5)
            geom = geometry_stats(dets, gts_by_img)
            cls_results[cname] = {"n_gt": npos, "n_det": len(dets), "ap50": ap50, "ap75": ap75,
                                  "ap50_95": ap5095, "ap_by_iou": {str(k): val for k, val in apd.items()},
                                  "pr_at_0.25": pr25, "pr_at_0.5": pr50, "geometry": geom}
            if not math.isnan(ap50):
                ap50_all.append(ap50)
            if not math.isnan(ap75):
                ap75_all.append(ap75)
            if not math.isnan(ap5095):
                ap5095_all.append(ap5095)
            per_class_rows.append({
                "view": v, "class": cname, "n_gt": npos, "n_det": len(dets),
                "ap50": ap50, "ap75": ap75, "ap50_95": ap5095,
                "p_at_0.25": pr25["precision"], "r_at_0.25": pr25["recall"],
                "f1_at_0.25": pr25["f1"], "p_at_0.5": pr50["precision"], "r_at_0.5": pr50["recall"],
                "geom_iou_median": geom.get("iou", {}).get("median"),
                "geom_angle_med": geom.get("angle_err_deg", {}).get("median"),
                "geom_center_norm_med": geom.get("center_err_norm", {}).get("median"),
            })
        summary["views"][v] = {
            "mAP50": float(np.mean(ap50_all)) if ap50_all else float("nan"),
            "mAP75": float(np.mean(ap75_all)) if ap75_all else float("nan"),
            "mAP50_95": float(np.mean(ap5095_all)) if ap5095_all else float("nan"),
            "classes_evaluated": len(ap50_all), "per_class": cls_results,
        }
        print(v, "mAP50=%.4f mAP75=%.4f mAP50-95=%.4f" % (
            summary["views"][v]["mAP50"], summary["views"][v]["mAP75"], summary["views"][v]["mAP50_95"]))

    (out / "summary5.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    with (out / "per_class5.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(per_class_rows[0].keys()))
        w.writeheader()
        w.writerows(per_class_rows)
    print("written", out / "summary5.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
