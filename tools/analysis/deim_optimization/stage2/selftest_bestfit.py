#!/usr/bin/env python3
"""Validate closed-form best rectangle fit against brute-force orientation search."""
from __future__ import annotations
from pathlib import Path as _Path
_PROJ = _Path(__file__).resolve().parents[4]
OUT_ROOT = _PROJ / 'out' / 'deim_optimization' / 'stage2'

import math
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from eval_five_views import best_rect_quad, poly_iou, hull


def brute(quad, n=20000):
    c = quad.mean(0)
    v1 = (quad[1] - quad[0]) / 2
    v2 = (quad[3] - quad[0]) / 2
    best = (None, 1e18)
    for phi in np.linspace(0, math.pi, n, endpoint=False):
        e = np.array([math.cos(phi), math.sin(phi)])
        f = np.array([-math.sin(phi), math.cos(phi)])
        u = v1.dot(e) * e
        v = v2.dot(f) * f
        loss = ((u - v1) ** 2).sum() + ((v - v2) ** 2).sum()
        if loss < best[1]:
            best = (np.array([c + u + v, c + u - v, c - u - v, c - u + v]), loss)
    return best[0]


rng = np.random.default_rng(0)
max_diff = 0.0
for _ in range(20):
    c = rng.uniform(100, 900, 2)
    ang = rng.uniform(0, math.pi)
    w = rng.uniform(20, 300); h = rng.uniform(10, 300)
    e = np.array([math.cos(ang), math.sin(ang)]); f = np.array([-math.sin(ang), math.cos(ang)])
    quad = np.array([c + e * w / 2 + f * h / 2, c + e * w / 2 - f * h / 2,
                     c - e * w / 2 - f * h / 2, c - e * w / 2 + f * h / 2])
    # shear the rectangle to emulate anisotropic scaling
    quad[:, 0] *= rng.uniform(0.3, 3.0)
    quad[:, 1] *= rng.uniform(0.3, 3.0)
    a = best_rect_quad(quad)
    b = brute(quad)
    d = poly_iou(hull(a), hull(b))
    max_diff = max(max_diff, 1 - d)
    print(f"iou(closed, brute)={d:.6f}  loss closed={((a - quad) ** 2).sum():.3f}")
print("max 1-IoU difference:", max_diff)
