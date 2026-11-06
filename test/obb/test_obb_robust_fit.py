"""Tests for the robust OBB rectangle fit used by affine/inverse geometry.

Covers:
- proper_rect_fit is exact (idempotent) for true rectangles;
- affine_obb remains exact for isotropic scaling and axis-aligned boxes;
- inverse_obb_to_source is exact for axis-aligned boxes and clearly better than
  the old "scale w/h, keep theta" mapping for rotated boxes under anisotropic
  resize (inherent rectangle-representation loss prevents exact recovery).
"""
from __future__ import annotations

import cv2
import numpy as np
import torch

from engine.deim.obb_geometry import (
    affine_obb,
    inverse_obb_to_source,
    proper_rect_fit,
    xywhr_to_xyxyxyxy,
)


def _poly(poly):
    return np.asarray(poly, dtype=np.float32).reshape(-1, 2)


def _iou(a, b):
    aa = abs(cv2.contourArea(_poly(a)))
    ab = abs(cv2.contourArea(_poly(b)))
    inter, _ = cv2.intersectConvexConvex(_poly(a), _poly(b))
    union = aa + ab - float(inter)
    return float(inter) / union if union > 0 else 0.0


def _old_mapping(net_box, orig_w, orig_h, img=1280.0):
    cx, cy, w, h, t = net_box
    return [cx * orig_w / img, cy * orig_h / img,
            w * orig_w / img, h * orig_h / img, t]


def test_proper_rect_fit_is_idempotent_for_rectangles():
    boxes = torch.tensor(
        [[100.0, 200.0, 80.0, 40.0, 0.3],
         [50.0, 60.0, 30.0, 30.0, 1.2],
         [500.0, 500.0, 200.0, 25.0, 2.6]],
        dtype=torch.float64,
    )
    quads = xywhr_to_xyxyxyxy(boxes)
    fit = proper_rect_fit(quads)
    fit_quads = xywhr_to_xyxyxyxy(fit)
    for q, fq in zip(quads, fit_quads):
        assert _iou(q.numpy(), fq.numpy()) > 0.9999


def test_affine_obb_isotropic_exact():
    box = torch.tensor([[400.0, 300.0, 120.0, 60.0, 0.7]], dtype=torch.float64)
    out = affine_obb(box, sx=0.5, sy=0.5)
    expected = torch.tensor([[200.0, 150.0, 60.0, 30.0, 0.7]], dtype=torch.float64)
    assert _iou(xywhr_to_xyxyxyxy(out)[0].numpy(),
                xywhr_to_xyxyxyxy(expected)[0].numpy()) > 0.9999


def test_affine_obb_axis_aligned_anisotropic_exact():
    box = torch.tensor([[400.0, 300.0, 120.0, 60.0, 0.0]], dtype=torch.float64)
    out = affine_obb(box, sx=0.5, sy=0.25)
    expected = torch.tensor([[200.0, 75.0, 60.0, 15.0, 0.0]], dtype=torch.float64)
    assert _iou(xywhr_to_xyxyxyxy(out)[0].numpy(),
                xywhr_to_xyxyxyxy(expected)[0].numpy()) > 0.9999


def test_inverse_obb_to_source_axis_aligned_exact():
    src = torch.tensor([[714.0, 1500.0, 160.0, 80.0, 0.0]], dtype=torch.float64)
    net = affine_obb(src, sx=1280.0 / 1428.0, sy=1280.0 / 3000.0)
    back = inverse_obb_to_source(net, 1428.0, 3000.0, 1280.0, 1280.0)
    assert _iou(xywhr_to_xyxyxyxy(back)[0].numpy(),
                xywhr_to_xyxyxyxy(src)[0].numpy()) > 0.9999


def test_inverse_obb_to_source_beats_old_mapping_for_rotated_box():
    src = torch.tensor([[714.0, 1500.0, 160.0, 80.0, 0.785398]], dtype=torch.float64)
    net = affine_obb(src, sx=1280.0 / 1428.0, sy=1280.0 / 3000.0)
    src_poly = xywhr_to_xyxyxyxy(src)[0].numpy()
    new_poly = xywhr_to_xyxyxyxy(
        inverse_obb_to_source(net, 1428.0, 3000.0, 1280.0, 1280.0))[0].numpy()
    old_poly = xywhr_to_xyxyxyxy(
        torch.tensor([_old_mapping(net[0].tolist(), 1428.0, 3000.0)], dtype=torch.float64))[0].numpy()
    iou_new, iou_old = _iou(new_poly, src_poly), _iou(old_poly, src_poly)
    assert iou_new > 0.8
    assert iou_new > iou_old + 0.2


def test_inverse_empty_boxes():
    boxes = torch.empty((0, 5), dtype=torch.float64)
    out = inverse_obb_to_source(boxes, 1000.0, 2000.0, 1280.0, 1280.0)
    assert out.shape == (0, 5)
