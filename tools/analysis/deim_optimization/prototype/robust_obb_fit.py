#!/usr/bin/env python3
"""Standalone prototype: robust OBB rectangle fit / affine transform / inverse mapping.

Purpose: provide a minimal, testable replacement for the repo's
`xyxyxyxy_to_xywhr`-based re-fit used in
  (a) training/validation transforms (`OBBResize` -> `affine_obb`), and
  (b) production inference inverse mapping (PostProcessor -> source coords).

No project file is modified by this module; it is a proposal prototype.
"""
from __future__ import annotations
from pathlib import Path as _Path
_PROJ = _Path(__file__).resolve().parents[4]
OUT_ROOT = _PROJ / 'out' / 'deim_optimization' / 'prototype'

import math

import torch
from torch import Tensor


def _xywhr_to_xyxyxyxy(xywhr: Tensor) -> Tensor:
    """(...,5) -> (...,4,2) cyclic corners. Same convention as repo."""
    w, h, angle = (xywhr[..., i : i + 1] for i in range(2, 5))
    cosa = torch.cos(angle)
    sina = torch.sin(angle)
    ctr = xywhr[..., :2]
    vec1 = torch.cat([w / 2 * cosa, w / 2 * sina], dim=-1)
    vec2 = torch.cat([-h / 2 * sina, h / 2 * cosa], dim=-1)
    return torch.stack([ctr + vec1 + vec2, ctr + vec1 - vec2,
                        ctr - vec1 - vec2, ctr - vec1 + vec2], dim=-2)


def proper_rect_fit(quads: Tensor) -> Tensor:
    """Least-squares rectangle fit of cyclic quadrilaterals (vectorized).

    Minimizes the sum of squared corner distances between the fitted rectangle and
    the input quadrilateral. For a parallelogram (which is what anisotropic scaling
    of a rectangle produces) this has a closed form:

        corners = c +- u +- v,  u _|_ v
        c = mean(corners), v1 = (p1-p0)/2, v2 = (p3-p0)/2
        maximize (v1.e)^2 + (v2.f)^2 over orientation e=(cos,sin), f=(-sin,cos)
        => phi = 0.5 * atan2(C, (A-B)/2), with
           A = a1^2 + b2^2, B = b1^2 + a2^2, C = a1*b1 - a2*b2, v1=(a1,b1), v2=(a2,b2)

    Args:
        quads: (..., 4, 2) cyclic corners (pixel or normalized, any unit).
    Returns:
        (..., 5) fitted rectangle as (cx, cy, w, h, theta), w >= h, theta in [0, pi).
    """
    v1 = (quads[..., 1, :] - quads[..., 0, :]) / 2.0
    v2 = (quads[..., 3, :] - quads[..., 0, :]) / 2.0
    c = quads.mean(dim=-2)
    a1, b1 = v1[..., 0], v1[..., 1]
    a2, b2 = v2[..., 0], v2[..., 1]
    A = a1 * a1 + b2 * b2
    B = b1 * b1 + a2 * a2
    C = a1 * b1 - a2 * b2
    phi = 0.5 * torch.atan2(C, (A - B) / 2.0)
    cos, sin = torch.cos(phi), torch.sin(phi)
    # e=(cos,sin), f=(-sin,cos)
    dot1 = v1[..., 0] * cos + v1[..., 1] * sin
    ux, uy = dot1 * cos, dot1 * sin
    dot2 = -v2[..., 0] * sin + v2[..., 1] * cos
    vx, vy = -dot2 * sin, dot2 * cos
    rect = torch.stack([c + torch.stack([ux + vx, uy + vy], -1),
                        c + torch.stack([ux - vx, uy - vy], -1),
                        c - torch.stack([ux + vx, uy + vy], -1),
                        c - torch.stack([ux - vx, uy - vy], -1)], dim=-2)
    # fitted rectangle is a true rectangle: the repo's fit is exact for rectangles
    from_quad = _rect_to_xywhr(rect)
    return from_quad


def _rect_to_xywhr(quads: Tensor) -> Tensor:
    """(...,4,2) true rectangle corners -> (...,5) xywhr (w>=h, theta in [0,pi))."""
    c = quads.mean(dim=-2)
    e1 = quads[..., 1, :] - quads[..., 0, :]
    e2 = quads[..., 3, :] - quads[..., 0, :]
    l1 = e1.norm(dim=-1)
    l2 = e2.norm(dim=-1)
    use1 = (l1 >= l2).unsqueeze(-1)
    w = torch.where(use1.squeeze(-1), l1, l2)
    h = torch.where(use1.squeeze(-1), l2, l1)
    long_edge = torch.where(use1, e1, e2)
    theta = torch.remainder(torch.atan2(long_edge[..., 1], long_edge[..., 0]), math.pi)
    return torch.stack([c[..., 0], c[..., 1], w, h, theta], dim=-1)


def affine_obb_robust(boxes_xywhr: Tensor, sx: float, sy: float,
                      tx: float = 0.0, ty: float = 0.0) -> Tensor:
    """Affine transform of OBBs with a robust rectangle re-fit (replaces repo affine_obb)."""
    if boxes_xywhr.numel() == 0:
        return boxes_xywhr
    v = _xywhr_to_xyxyxyxy(boxes_xywhr).clone()
    v[..., 0] = v[..., 0] * sx + tx
    v[..., 1] = v[..., 1] * sy + ty
    return proper_rect_fit(v)


def inverse_obb_to_source(net_boxes_xywhr: Tensor, orig_w: float, orig_h: float,
                          imgsz: float = 1280.0) -> Tensor:
    """Inverse of the square-stretch preprocessing, robust version.

    net_boxes: (...,5) in NETWORK pixel coordinates (imgsz x imgsz).
    Returns source-space (...,5) xywhr by inverse-scaling all 4 corners and
    least-squares rectangle fitting.
    """
    if net_boxes_xywhr.numel() == 0:
        return net_boxes_xywhr
    v = _xywhr_to_xyxyxyxy(net_boxes_xywhr).clone()
    v[..., 0] = v[..., 0] * (orig_w / imgsz)
    v[..., 1] = v[..., 1] * (orig_h / imgsz)
    return proper_rect_fit(v)
