#!/usr/bin/env python3
"""Illustrative figure for Stage 1: 3 representative cases in source coordinates."""
from __future__ import annotations
from pathlib import Path as _Path
_PROJ = _Path(__file__).resolve().parents[4]
OUT_ROOT = _PROJ / 'out' / 'deim_optimization' / 'stage1'

import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

PROD_REPO = Path("/mnt/d/cx/projects/01_DigitalSurveryCv2D/code/dl_momvc_v2")
sys.path.insert(0, str(PROD_REPO / "third_party" / "deimv2_obb"))
from engine.deim.obb_geometry import affine_obb, xywhr_to_xyxyxyxy, xyxyxyxy_to_xywhr  # noqa: E402

OUT = OUT_ROOT / "stage1_roundtrip"
DST = 1280
CASES = [
    ("isotropic control (src W/H=1.00)", 1.0, 2.0, 64.0, 45.0),
    ("typical business (src W/H=0.476)", 0.476, 2.0, 64.0, 45.0),
    ("landscape outlier (src W/H=2.424)", 2.424, 2.0, 64.0, 45.0),
]


def draw(ax, title, src_ratio, box_ratio, long_side, deg):
    h_src = 3000
    w_src = max(400, int(round(h_src * src_ratio)))
    sx, sy = DST / w_src, DST / h_src
    theta = math.radians(deg)
    src = torch.tensor([[0.5 * w_src, 0.5 * h_src, long_side, long_side / box_ratio, theta]],
                       dtype=torch.float64)
    src_poly = xywhr_to_xyxyxyxy(src)[0].numpy()
    net = affine_obb(src, sx=sx, sy=sy)
    net_poly = xywhr_to_xyxyxyxy(net)[0].numpy()
    target = net_poly.copy()
    target[:, 0] /= sx
    target[:, 1] /= sy
    cur = net.clone()
    cur[:, 0] *= w_src / DST
    cur[:, 1] *= h_src / DST
    cur[:, 2] *= w_src / DST
    cur[:, 3] *= h_src / DST
    cur_poly = xywhr_to_xyxyxyxy(cur)[0].numpy()
    cand = xyxyxyxy_to_xywhr(torch.tensor(target[None, ...], dtype=torch.float64))
    cand_poly = xywhr_to_xyxyxyxy(cand)[0].numpy()

    def closed(p):
        return np.vstack([p, p[0]])

    ax.plot(*closed(src_poly).T, "k-", lw=2.2, label="source GT")
    ax.plot(*closed(target).T, "m--", lw=2.0, label="strict inverse target (parallelogram)")
    ax.plot(*closed(cur_poly).T, "r-", lw=1.6, label="current postprocessor")
    ax.plot(*closed(cand_poly).T, "b:", lw=2.0, label="candidate corner-inverse+refit")
    ax.set_title(f"{title}\nanisotropy={max(sx/sy,sy/sx):.2f}, angle={deg}°, box aspect={box_ratio}", fontsize=9)
    ax.set_aspect("equal")
    ax.grid(alpha=0.2)
    pad = 260
    ax.set_xlim(0.5 * w_src - pad, 0.5 * w_src + pad)
    ax.set_ylim(0.5 * h_src - pad, 0.5 * h_src + pad)


fig, axes = plt.subplots(1, 3, figsize=(15, 5.2), constrained_layout=True)
for ax, case in zip(axes, CASES):
    draw(ax, *case)
axes[0].legend(fontsize=7, loc="upper right")
fig.suptitle("Stage 1: OBB geometry under square-resize (source-coordinate view)", fontsize=11)
fig.savefig(OUT / "stage1_cases.png", dpi=150)
print("saved", OUT / "stage1_cases.png")
