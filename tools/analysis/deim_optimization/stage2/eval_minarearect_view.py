from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from eval_five_views import (  # noqa: E402
    DATA, box_to_poly, compute_ap_for_class, geometry_stats, hull,
    load_classes, load_preds, parse_label_file, poly_iou, poly_to_box, pr_at_threshold,
)

OUT_ROOT = HERE.parents[3] / "out" / "deim_optimization" / "stage2"
DST = 1280.0

# repo forward transform for oracle
GEOM = Path("/mnt/d/cx/projects/01_DigitalSurveryCv2D/code/dl_momvc_v2/third_party/deimv2_obb")
sys.path.insert(0, str(GEOM))
from engine.deim.obb_geometry import affine_obb, xywhr_to_xyxyxyxy  # noqa: E402


def minarearect_poly(quad: np.ndarray) -> np.ndarray:
    rect = cv2.minAreaRect(np.asarray(quad, np.float32).reshape(-1, 2))
    pts = cv2.boxPoints(rect)
    return hull(pts.astype(np.float64))


def ls_poly(quad):
    """least-squares rectangle fit (closed form), for oracle comparison."""
    v1 = (quad[1] - quad[0]) / 2.0
    v2 = (quad[3] - quad[0]) / 2.0
    c = quad.mean(axis=0)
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
    return hull(np.array([c + u + v, c + u - v, c - u - v, c - u + v]))


def main():
    classes = load_classes()
    preds = load_preds(OUT_ROOT / "preds" / "preds_val.jsonl")
    print("images:", len(preds))

    # ---- model-level view: D2d minAreaRect ----
    dets_by_cls = {i: [] for i in range(len(classes))}
    gts_by_cls = {i: {} for i in range(len(classes))}
    for name, rec in preds.items():
        lp = DATA / "labels" / "val" / (Path(name).stem + ".txt")
        if not lp.exists():
            continue
        w, h = float(rec["src_w"]), float(rec["src_h"])
        sx, sy = DST / w, DST / h
        for cls, poly in parse_label_file(lp, w, h):
            gts_by_cls[cls].setdefault(name, []).append(hull(poly))
        for lab, box, sc in zip(rec["labels"], rec["boxes"], rec["scores"]):
            if sc < 1e-6:
                continue
            net = box_to_poly(box)
            src = net.copy()
            src[:, 0] /= sx
            src[:, 1] /= sy
            dets_by_cls[int(lab)].append((name, float(sc), minarearect_poly(src)))

    summary = {"view": "D2d_minAreaRect", "images": len(preds), "classes": {}}
    ap50s, ap75s, ap5095s = [], [], []
    for ci, cname in enumerate(classes):
        gts = gts_by_cls[ci]
        npos = sum(len(v) for v in gts.values())
        dets = sorted(dets_by_cls[ci], key=lambda x: -x[1])
        apd = compute_ap_for_class(dets, gts, npos)
        vals = [apd[k] for k in sorted(apd)]
        ap50 = apd.get(0.5, float("nan"))
        ap75 = apd.get(0.75, float("nan"))
        ap5095 = float(np.nanmean(vals)) if vals else float("nan")
        pr25 = pr_at_threshold(dets, gts, npos, 0.25)
        geom = geometry_stats(dets, gts)
        summary["classes"][cname] = {"n_gt": npos, "n_det": len(dets), "ap50": ap50, "ap75": ap75,
                                     "ap50_95": ap5095, "p_0.25": pr25["precision"], "r_0.25": pr25["recall"],
                                     "geom_angle_med": geom.get("angle_err_deg", {}).get("median"),
                                     "geom_center_norm_med": geom.get("center_err_norm", {}).get("median")}
        if not math.isnan(ap50):
            ap50s.append(ap50)
        if not math.isnan(ap75):
            ap75s.append(ap75)
        if not math.isnan(ap5095):
            ap5095s.append(ap5095)
    summary["overall"] = {"mAP50": float(np.mean(ap50s)), "mAP75": float(np.mean(ap75s)),
                          "mAP50_95": float(np.mean(ap5095s))}
    print("D2d minAreaRect:", summary["overall"])

    # ---- oracle: perfect model -> repo forward refit -> inverse -> minAreaRect vs LS ----
    orc = {"minAreaRect": [], "least_squares": [], "current": []}
    for lp in sorted((DATA / "labels" / "val").glob("*.txt")):
        cands = list((DATA / "images" / "val").glob(lp.stem + ".*"))
        if not cands:
            continue
        with Image.open(cands[0]) as im:
            w, h = im.size
        sx, sy = DST / w, DST / h
        for ln in lp.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = ln.split()
            if len(parts) < 9:
                continue
            v = [float(x) for x in parts[1:9]]
            srcq = np.array([[v[0] * w, v[1] * h], [v[2] * w, v[3] * h],
                             [v[4] * w, v[5] * h], [v[6] * w, v[7] * h]])
            box = poly_to_box(srcq)
            net = affine_obb(torch.tensor(box[None, :], dtype=torch.float64), sx=sx, sy=sy)
            netq = xywhr_to_xyxyxyxy(net)[0].numpy()
            inv = netq.copy()
            inv[:, 0] /= sx
            inv[:, 1] /= sy
            orc["minAreaRect"].append(poly_iou(minarearect_poly(inv), hull(srcq)))
            orc["least_squares"].append(poly_iou(ls_poly(inv), hull(srcq)))
            cur = net.clone()
            cur[:, 0] *= w / DST; cur[:, 1] *= h / DST
            cur[:, 2] *= w / DST; cur[:, 3] *= h / DST
            curq = xywhr_to_xyxyxyxy(cur)[0].numpy()
            orc["current"].append(poly_iou(hull(curq), hull(srcq)))
    oracle = {}
    for k, v in orc.items():
        a = np.array(v)
        oracle[k] = {"n": int(a.size), "iou_median": float(np.median(a)),
                     "below_0.5_pct": float(100 * (a < 0.5).mean())}
    print("oracle:", oracle)
    summary["oracle"] = oracle
    (OUT_ROOT / "minarearect_view.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                                    encoding="utf-8")
    print("written", OUT_ROOT / "minarearect_view.json")
    print(json.dumps(summary["overall"], indent=1))


if __name__ == "__main__":
    main()
