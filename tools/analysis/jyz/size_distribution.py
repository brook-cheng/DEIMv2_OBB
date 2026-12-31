#!/usr/bin/env python3
"""Target-size distribution under the actual OBBResize geometry.

The repository's OBBResize resizes an image directly to (R, R) without
preserving aspect ratio: it scales x by R / original_width and y by
R / original_height, then fits an OBB with engine.deim.obb_geometry.affine_obb
(least-squares rectangle fit of the transformed four corners).

This script reproduces that pipeline on YOLO-OBB labels for the five-class
business ablation dataset. It computes rotated-box short/long edge
distributions per class at R in {640, 960, 1024, 1280}. It deliberately does
not simulate stochastic train-time augmentations (Mosaic, crop, flip, zoom).

Usage (on the machine holding the dataset):
    python3 size_distribution.py --dataset /path/to/dataset --out result.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
from collections import defaultdict
from pathlib import Path

from PIL import Image

RESOLUTIONS = [640, 960, 1024, 1280]
SPLITS = ["train", "val"]
FINE_BINS = [
    ("<8", 0.0, 8.0),
    ("[8,12)", 8.0, 12.0),
    ("[12,16)", 12.0, 16.0),
    ("[16,24)", 16.0, 24.0),
    ("[24,32)", 24.0, 32.0),
    ("[32,64)", 32.0, 64.0),
    ("[64,128)", 64.0, 128.0),
    ("[128,256)", 128.0, 256.0),
    (">=256", 256.0, float("inf")),
]


def percentile(sorted_vals, q):
    if not sorted_vals:
        return None
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    rank = (len(sorted_vals) - 1) * q
    lo = int(math.floor(rank))
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = rank - lo
    return float(sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo]))


def summary(vals):
    vals = sorted(float(v) for v in vals)
    if not vals:
        return {"n": 0}
    mean = sum(vals) / len(vals)
    var = sum((v - mean) ** 2 for v in vals) / len(vals)
    return {
        "n": len(vals),
        "mean": mean,
        "std": math.sqrt(var),
        "min": vals[0],
        "p5": percentile(vals, 0.05),
        "p25": percentile(vals, 0.25),
        "p50": percentile(vals, 0.50),
        "p75": percentile(vals, 0.75),
        "p95": percentile(vals, 0.95),
        "p99": percentile(vals, 0.99),
        "max": vals[-1],
    }


def bins_of(vals):
    out = []
    n = len(vals)
    for name, lo, hi in FINE_BINS:
        cnt = sum(1 for v in vals if (v >= lo and v < hi))
        out.append({"bin": name, "count": cnt, "fraction": (cnt / n if n else 0.0)})
    return out


def xyxyxyxy_to_xywhr(pts):
    """Matches engine.deim.obb_geometry.xyxyxyxy_to_xywhr."""
    cx = sum(p[0] for p in pts) / 4.0
    cy = sum(p[1] for p in pts) / 4.0
    p0 = pts[0]
    dists = [(p[0] - p0[0]) ** 2 + (p[1] - p0[1]) ** 2 for p in pts]
    order = sorted(range(4), key=lambda i: dists[i])
    i1, i2 = order[1], order[2]
    e1 = (pts[i1][0] - p0[0], pts[i1][1] - p0[1])
    e2 = (pts[i2][0] - p0[0], pts[i2][1] - p0[1])
    l1 = math.hypot(*e1)
    l2 = math.hypot(*e2)
    if l1 >= l2:
        w, h, ex, ey = l1, l2, e1[0], e1[1]
    else:
        w, h, ex, ey = l2, l1, e2[0], e2[1]
    theta = math.atan2(ey, ex) % math.pi
    return cx, cy, w, h, theta


def affine_obb_wh(box, sx, sy):
    """Matches affine_obb: transform corners, then proper_rect_fit.

    Returns fitted (long_edge, short_edge) in output pixels.
    """
    cx, cy, w, h, theta = box
    cosa, sina = math.cos(theta), math.sin(theta)
    v1 = (w / 2.0 * cosa, w / 2.0 * sina)
    v2 = (-h / 2.0 * sina, h / 2.0 * cosa)
    # xywhr_to_xyxyxyxy order
    corners = [
        (cx + v1[0] + v2[0], cy + v1[1] + v2[1]),
        (cx + v1[0] - v2[0], cy + v1[1] - v2[1]),
        (cx - v1[0] - v2[0], cy - v1[1] - v2[1]),
        (cx - v1[0] + v2[0], cy - v1[1] + v2[1]),
    ]
    q = [(x * sx, y * sy) for x, y in corners]
    u1 = ((q[1][0] - q[0][0]) / 2.0, (q[1][1] - q[0][1]) / 2.0)
    u2 = ((q[3][0] - q[0][0]) / 2.0, (q[3][1] - q[0][1]) / 2.0)
    a1, b1 = u1
    a2, b2 = u2
    A = a1 * a1 + b2 * b2
    B = b1 * b1 + a2 * a2
    C = a1 * b1 - a2 * b2
    phi = 0.5 * math.atan2(C, (A - B) / 2.0)
    cos, sin = math.cos(phi), math.sin(phi)
    dot1 = u1[0] * cos + u1[1] * sin
    ux, uy = dot1 * cos, dot1 * sin
    dot2 = -u2[0] * sin + u2[1] * cos
    vx, vy = -dot2 * sin, dot2 * cos
    len_u = math.hypot(ux, uy) * 2.0
    len_v = math.hypot(vx, vy) * 2.0
    return max(len_u, len_v), min(len_u, len_v)


def read_classes(dataset):
    p = dataset / "classes.txt"
    return [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def load_split(dataset, split, classes):
    img_dir = dataset / "images" / split
    lbl_dir = dataset / "labels" / split
    files = sorted(
        f for f in os.listdir(img_dir)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    )
    rows = []
    image_sizes = []
    image_targets = defaultdict(set)
    for fn in files:
        stem = os.path.splitext(fn)[0]
        lp = lbl_dir / f"{stem}.txt"
        if not lp.exists():
            raise RuntimeError(f"missing label for {fn}")
        with Image.open(img_dir / fn) as im:
            W, H = im.size
        image_sizes.append((W, H))
        lines = [ln.split() for ln in lp.read_text(encoding="utf-8").splitlines() if ln.strip()]
        for p in lines:
            if len(p) != 9:
                raise RuntimeError(f"bad label line in {fn}")
            cid = int(p[0])
            if cid < 0 or cid >= len(classes):
                raise RuntimeError(f"class id out of range in {fn}")
            pts = [(float(p[1 + 2 * i]), float(p[2 + 2 * i])) for i in range(4)]
            # Dataset parse: normalized -> original pixels.
            pts_px = [(x * W, y * H) for x, y in pts]
            obb = xyxyxyxy_to_xywhr(pts_px)
            # xyxyxyxy_to_xywhr already returns w >= h.
            orig_long, orig_short = obb[2], obb[3]
            rows.append({
                "stem": stem, "W": W, "H": H, "cid": cid, "cls": classes[cid],
                "pts_norm": pts, "obb": obb,
                "orig_long": orig_long, "orig_short": orig_short,
            })
            image_targets[classes[cid]].add(stem)
    return rows, image_sizes, image_targets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    ds = Path(args.dataset)
    classes = read_classes(ds)
    result = {
        "meta": {
            "dataset": str(ds),
            "classes": classes,
            "resolutions": RESOLUTIONS,
            "splits": SPLITS,
            "transform": (
                "OBBResize direct resize to R x R (no aspect-ratio preservation): "
                "sx=R/W, sy=R/H; OBB parse in original pixels then affine_obb "
                "least-squares rectangle fit. Static geometric targets only; "
                "no stochastic Mosaic/crop/flip/zoom augmentation."
            ),
            "size_metric": "rotated OBB short edge and long edge in output pixels",
            "fine_bins_short_edge_px": [b[0] for b in FINE_BINS],
            "percentiles": [5, 25, 50, 75, 95, 99],
        },
        "image_stats": {},
        "splits": {},
    }
    for split in SPLITS:
        rows, image_sizes, image_targets = load_split(ds, split, classes)
        widths = sorted(w for w, h in image_sizes)
        heights = sorted(h for w, h in image_sizes)
        aspects = sorted(w / h for w, h in image_sizes)
        result["image_stats"][split] = {
            "n_images": len(image_sizes),
            "n_boxes": len(rows),
            "width": summary(widths),
            "height": summary(heights),
            "aspect_w_over_h": summary(aspects),
            "portrait_w_lt_h": sum(1 for w, h in image_sizes if w < h),
            "landscape_w_gt_h": sum(1 for w, h in image_sizes if w > h),
            "square": sum(1 for w, h in image_sizes if w == h),
            "per_class_images": {c: len(image_targets.get(c, set())) for c in classes},
            "per_class_boxes": {
                c: sum(1 for r in rows if r["cls"] == c) for c in classes
            },
        }
        result["splits"][split] = {
            "original_px": {},
            "resolutions": {},
        }
        # Original pixel-space fitted OBB.
        for group in ["all"] + classes:
            rs = rows if group == "all" else [r for r in rows if r["cls"] == group]
            result["splits"][split]["original_px"][group] = {
                "n_boxes": len(rs),
                "short": summary([r["orig_short"] for r in rs]),
                "long": summary([r["orig_long"] for r in rs]),
            }
        for R in RESOLUTIONS:
            res_out = {}
            for group in ["all"] + classes:
                rs = rows if group == "all" else [r for r in rows if r["cls"] == group]
                shorts, longs, ratios = [], [], []
                for r in rs:
                    long_e, short_e = affine_obb_wh(r["obb"], R / r["W"], R / r["H"])
                    if short_e > 0:
                        shorts.append(short_e)
                        longs.append(long_e)
                        ratios.append(long_e / short_e)
                sorted_shorts = sorted(shorts)
                sorted_longs = sorted(longs)
                qgrid = [percentile(sorted_shorts, q / 100.0) for q in range(1, 100)]
                lgrid = [percentile(sorted_longs, q / 100.0) for q in range(1, 100)]
                n = len(shorts)
                res_out[group] = {
                    "n_boxes": len(shorts),
                    "short": summary(shorts),
                    "long": summary(longs),
                    "aspect_long_over_short": summary(ratios),
                    "short_bins": bins_of(shorts),
                    "short_quantiles_q01_99": qgrid,
                    "long_quantiles_q01_99": lgrid,
                    "short_thresholds": {
                        "lt8": {
                            "count": sum(1 for v in shorts if v < 8.0),
                            "fraction": (sum(1 for v in shorts if v < 8.0) / n if n else 0.0),
                        },
                        "lt16": {
                            "count": sum(1 for v in shorts if v < 16.0),
                            "fraction": (sum(1 for v in shorts if v < 16.0) / n if n else 0.0),
                        },
                        "lt32": {
                            "count": sum(1 for v in shorts if v < 32.0),
                            "fraction": (sum(1 for v in shorts if v < 32.0) / n if n else 0.0),
                        },
                    },
                }
            result["splits"][split]["resolutions"][str(R)] = res_out
        print(f"[done] split={split} images={len(image_sizes)} boxes={len(rows)}", flush=True)
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
