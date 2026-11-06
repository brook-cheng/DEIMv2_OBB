#!/usr/bin/env python3
"""Self-test for the three-view evaluator (synthetic, CPU only)."""
from __future__ import annotations
from pathlib import Path as _Path
_PROJ = _Path(__file__).resolve().parents[4]
OUT_ROOT = _PROJ / 'out' / 'deim_optimization' / 'stage2'

import math
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from eval_three_views import (  # noqa: E402
    build_view, compute_ap_for_class, poly_iou, poly_to_box, box_to_poly, hull,
)

GEOM = Path("/mnt/d/cx/projects/01_DigitalSurveryCv2D/code/dl_momvc_v2/third_party/deimv2_obb")
sys.path.insert(0, str(GEOM))
from engine.deim.obb_geometry import affine_obb, xywhr_to_xyxyxyxy  # noqa: E402


def make_record(w, h, src_boxes):
    """Forward-transform source boxes (cx,cy,w,h,theta) to net 1280 space and build a pred record."""
    sx, sy = 1280.0 / w, 1280.0 / h
    boxes = affine_obb(torch.tensor(src_boxes, dtype=torch.float64), sx=sx, sy=sy).numpy()
    return {"image": "x", "src_w": w, "src_h": h,
            "labels": [0] * len(boxes), "boxes": boxes.tolist(), "scores": [1.0] * len(boxes)}


def test_ap_d1_exact():
    w, h = 1428, 3000
    src = [[w / 2, h / 2, 160.0, 80.0, math.radians(45)],
           [w / 3, h / 3, 120.0, 40.0, math.radians(15)]]
    rec = make_record(w, h, src)
    gt_src = [(0, hull(box_to_poly(b))) for b in src]
    dets, gts = build_view(rec, "D1_net", gt_src, w, h)
    gts_by_img = {"x": [g for _, g in gts]}
    dets = [("x", s, p) for _, s, p in dets]
    ap = compute_ap_for_class(dets, gts_by_img, len(gts_by_img["x"]))
    ap50 = ap[0.5]
    print("D1 exact-reconstruction AP50 =", round(ap50, 4), "(expect 1.0)")
    assert abs(ap50 - 1.0) < 1e-9


def test_mapping_recovery():
    w, h = 1428, 3000
    src = [[w / 2, h / 2, 160.0, 80.0, math.radians(45)]]
    rec = make_record(w, h, src)
    gt_src = [(0, hull(box_to_poly(b))) for b in src]
    d2a_dets, _ = build_view(rec, "D2a_current", gt_src, w, h)
    d2b_dets, _ = build_view(rec, "D2b_candidate", gt_src, w, h)
    iou_a = poly_iou(d2a_dets[0][2], gt_src[0][1])
    iou_b = poly_iou(d2b_dets[0][2], gt_src[0][1])
    print(f"D2a IoU={iou_a:.3f}, D2b IoU={iou_b:.3f} (expect D2b > D2a for this case)")
    assert iou_b > iou_a


def test_ap_shifted_lower():
    w, h = 1428, 3000
    src = [[w / 2, h / 2, 160.0, 80.0, math.radians(45)]]
    rec = make_record(w, h, src)
    # shift prediction by 300 px in net space -> mismatch
    rec["boxes"] = [[b[0] + 300, b[1], b[2], b[3], b[4]] for b in rec["boxes"]]
    gt_src = [(0, hull(box_to_poly(b))) for b in src]
    dets, gts = build_view(rec, "D1_net", gt_src, w, h)
    gts_by_img = {"x": [g for _, g in gts]}
    dets = [("x", s, p) for _, s, p in dets]
    ap = compute_ap_for_class(dets, gts_by_img, 1)
    print("D1 shifted AP50 =", round(ap[0.5], 4), "(expect 0.0)")
    assert ap[0.5] == 0.0


def test_label_parse():
    from eval_three_views import parse_label_file
    p = Path("/mnt/d/project_data/model_test/deimv2_obb_train_data/jyz/labels/val")
    f = sorted(p.glob("*.txt"))[0]
    boxes = parse_label_file(f, 1000.0, 2000.0)
    print("parsed", f.name, "boxes:", len(boxes), "first poly:\n", np.round(boxes[0][1], 1))
    assert len(boxes) > 0


if __name__ == "__main__":
    test_label_parse()
    test_ap_d1_exact()
    test_mapping_recovery()
    test_ap_shifted_lower()
    print("ALL SELFTESTS PASSED")
