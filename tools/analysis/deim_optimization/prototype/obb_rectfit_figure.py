#!/usr/bin/env python3
"""Figure for the inverse-transform design: parallelogram -> least-squares rectangle.

Left panel: input parallelogram (4 corners after inverse scaling), with center c and
half-edge vectors v1, v2.
Right panel: same parallelogram plus the fitted rectangle, with half axes u, v and
corner residuals.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

PROD = Path("/mnt/d/cx/projects/01_DigitalSurveryCv2D/code/dl_momvc_v2/third_party/deimv2_obb")
sys.path.insert(0, str(PROD))
from engine.deim.obb_geometry import affine_obb, xywhr_to_xyxyxyxy, xyxyxyxy_to_xywhr  # noqa: E402

OUT = Path("/mnt/d/cx/thired/deimv2_daod/figures/obb_rectangle_fit_principle.png")
OUT.parent.mkdir(parents=True, exist_ok=True)


def best_rect(quad):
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
    corners = np.array([c + u + v, c + u - v, c - u - v, c - u + v])
    return c, u, v, corners


# Concrete example: source box 160x80 @45 deg, image 1428x3000.
w_img, h_img = 1428.0, 3000.0
sx, sy = 1280.0 / w_img, 1280.0 / h_img
src = torch.tensor([[w_img / 2, h_img / 2, 160.0, 80.0, math.radians(45.0)]], dtype=torch.float64)
net = affine_obb(src, sx=sx, sy=sy)                      # training-style forward fit
net_quad = xywhr_to_xyxyxyxy(net)[0].numpy()
par = net_quad.copy()                                    # exact inverse of the network rectangle
par[:, 0] /= sx
par[:, 1] /= sy
c, u, v, rect = best_rect(par)
# reorder rectangle corners to match parallelogram corner order (nearest matching)
perm = [int(np.argmin(((rect - p) ** 2).sum(axis=1))) for p in par]
rect_ordered = rect[perm]

v1 = (par[1] - par[0]) / 2.0
v2 = (par[3] - par[0]) / 2.0

fig, axes = plt.subplots(1, 2, figsize=(15, 7.2), constrained_layout=True)
for ax in axes:
    ax.set_aspect("equal")
    ax.grid(alpha=0.18)

def closed(p):
    return np.vstack([p, p[:1]])

# ---------------- Panel A ----------------
ax = axes[0]
ax.plot(*closed(par).T, color="#1f5fbf", lw=2.4, label="input quad after inverse scaling")
ax.scatter(par[:, 0], par[:, 1], color="#1f5fbf", s=40, zorder=5)
for i, p in enumerate(par):
    ax.annotate(f"p{i}", p, textcoords="offset points", xytext=(8, 6), fontsize=12)
ax.scatter([c[0]], [c[1]], color="k", marker="x", s=60, zorder=6)
ax.annotate("c (center = mean of 4 corners)", c, textcoords="offset points", xytext=(10, -14), fontsize=10)

ax.annotate("", xy=(c[0] + v1[0], c[1] + v1[1]), xytext=(c[0], c[1]),
            arrowprops=dict(arrowstyle="->", color="#d62728", lw=2))
ax.annotate("", xy=(c[0] + v2[0], c[1] + v2[1]), xytext=(c[0], c[1]),
            arrowprops=dict(arrowstyle="->", color="#2ca02c", lw=2))
ax.text(c[0] + v1[0] * 1.02, c[1] + v1[1] * 1.02, "v1 = (p1-p0)/2", color="#d62728", fontsize=11)
ax.text(c[0] + v2[0] * 1.05 + 6, c[1] + v2[1] * 1.05, "v2 = (p3-p0)/2", color="#2ca02c", fontsize=11)
ax.set_title("A. Input: parallelogram  corners = c +- v1 +- v2", fontsize=12)
ax.legend(loc="upper right", fontsize=9)

# ---------------- Panel B ----------------
ax = axes[1]
ax.plot(*closed(par).T, color="#1f5fbf", lw=2.4, label="input parallelogram")
ax.plot(*closed(rect_ordered).T, color="#d62728", lw=2.2, ls="--", label="fitted rectangle (least squares)")
ax.scatter(rect_ordered[:, 0], rect_ordered[:, 1], color="#d62728", s=36, zorder=5)
ax.scatter([c[0]], [c[1]], color="k", marker="x", s=60, zorder=6)
ax.annotate("", xy=(c[0] + u[0], c[1] + u[1]), xytext=(c[0], c[1]),
            arrowprops=dict(arrowstyle="->", color="#9467bd", lw=2.4))
ax.annotate("", xy=(c[0] + v[0], c[1] + v[1]), xytext=(c[0], c[1]),
            arrowprops=dict(arrowstyle="->", color="#ff7f0e", lw=2.4))
ax.text(c[0] + u[0] * 1.02, c[1] + u[1] * 1.02 - 8, "u", color="#9467bd", fontsize=14)
ax.text(c[0] + v[0] * 1.02 + 6, c[1] + v[1] * 1.02, "v", color="#ff7f0e", fontsize=14)
for p, q in zip(par, rect_ordered):
    ax.plot([p[0], q[0]], [p[1], q[1]], color="gray", lw=1.0, ls=":")
ax.set_title("B. Best rectangle  corners = c +- u +- v,  u _|_ v", fontsize=12)
ax.legend(loc="upper right", fontsize=9)

# annotate objective
axes[1].text(0.02, 0.02,
             "minimize sum ||(c+-u+-v) - (c+-v1+-v2)||^2\n= 4(||u-v1||^2 + ||v-v2||^2), subject to u _|_ v",
             transform=axes[1].transAxes, fontsize=9.5, color="#333333", va="bottom")
fig.suptitle("Inverse transform Step 3: project the inverse-scaled parallelogram back to a rectangle", fontsize=13)
fig.savefig(OUT, dpi=160)
print("saved", OUT)
print("quad:", np.round(par, 1).tolist())
print("rect:", np.round(rect_ordered, 1).tolist())
