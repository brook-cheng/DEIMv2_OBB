"""Figure: geometric interpretation of the least-squares rectangle fit.

Panel A: input parallelogram with its two half-diagonals a, b.
Panel B: unit diagonal directions and their sum/difference (the optimal axes),
overlaid with the fitted rectangle.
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

sys.path.insert(0, "/mnt/d/cx/thired/deimv2_daod")
from engine.deim.obb_geometry import (  # noqa: E402
    affine_obb,
    proper_rect_fit,
    xywhr_to_xyxyxyxy,
)

OUT = Path("/mnt/d/cx/thired/deimv2_daod/figures/obb_diagonal_bisector_principle.png")
OUT.parent.mkdir(parents=True, exist_ok=True)

w_img, h_img = 1428.0, 3000.0
sx, sy = 1280.0 / w_img, 1280.0 / h_img
src = torch.tensor([[w_img / 2, h_img / 2, 160.0, 80.0, math.radians(45.0)]], dtype=torch.float64)
net = affine_obb(src, sx=sx, sy=sy)
net_quad = xywhr_to_xyxyxyxy(net)[0].numpy()
par = net_quad.copy()
par[:, 0] /= sx
par[:, 1] /= sy
c = par.mean(axis=0)
v1 = (par[1] - par[0]) / 2.0
v2 = (par[3] - par[0]) / 2.0
a = (par[2] - par[0]) / 2.0   # = v1 + v2
b = (par[1] - par[3]) / 2.0   # = v1 - v2
ua, ub = a / np.linalg.norm(a), b / np.linalg.norm(b)
e = ua + ub; e /= np.linalg.norm(e)
f = ua - ub; f /= np.linalg.norm(f)
fit = proper_rect_fit(torch.tensor(par[None, ...], dtype=torch.float64))[0].numpy()
fit_poly = xywhr_to_xyxyxyxy(torch.tensor(fit[None], dtype=torch.float64))[0].numpy()


def closed(p):
    return np.vstack([p, p[:1]])


fig, axes = plt.subplots(1, 2, figsize=(15, 7.2), constrained_layout=True)
for ax in axes:
    ax.set_aspect("equal")
    ax.grid(alpha=0.15)

# ---------- Panel A ----------
ax = axes[0]
ax.plot(*closed(par).T, color="#1f5fbf", lw=2.4, label="parallelogram")
ax.scatter(par[:, 0], par[:, 1], color="#1f5fbf", s=40, zorder=5)
for i, p in enumerate(par):
    ax.annotate(f"p{i}", p, textcoords="offset points", xytext=(8, 6), fontsize=12)
ax.scatter([c[0]], [c[1]], color="k", marker="x", s=60, zorder=6)
for vec, col, lab in [(a, "#9467bd", "a = (p2-p0)/2 = v1+v2"),
                      (b, "#2ca02c", "b = (p1-p3)/2 = v1-v2")]:
    ax.annotate("", xy=(c[0] + vec[0], c[1] + vec[1]), xytext=(c[0], c[1]),
                arrowprops=dict(arrowstyle="->", color=col, lw=2.2))
    ax.text(c[0] + vec[0] * 1.05 + 5, c[1] + vec[1] * 1.05, lab, color=col, fontsize=10)
ax.set_xlim(c[0]-max(np.linalg.norm(a), np.linalg.norm(b))*1.25, c[0]+max(np.linalg.norm(a), np.linalg.norm(b))*1.25)
ax.set_ylim(c[1]-max(np.linalg.norm(a), np.linalg.norm(b))*1.25, c[1]+max(np.linalg.norm(a), np.linalg.norm(b))*1.25)
ax.set_title("A. Parallelogram and its half-diagonals a, b", fontsize=12)
ax.legend(loc="upper right", fontsize=9)

# ---------- Panel B ----------
ax = axes[1]
ax.plot(*closed(par).T, color="#1f5fbf", lw=2.0, alpha=0.55, label="parallelogram")
ax.plot(*closed(fit_poly).T, color="#d62728", lw=2.2, ls="--", label="fitted rectangle")
ax.scatter([c[0]], [c[1]], color="k", marker="x", s=60, zorder=6)
scale = max(np.linalg.norm(a), np.linalg.norm(b)) * 1.15
for vec, col, lab in [(ua, "#9467bd", "unit diagonal a"),
                      (ub, "#2ca02c", "unit diagonal b")]:
    ax.annotate("", xy=(c[0] + vec[0] * scale, c[1] + vec[1] * scale), xytext=(c[0], c[1]),
                arrowprops=dict(arrowstyle="->", color=col, lw=1.8, ls="--"))
    ax.text(c[0] + vec[0] * scale * 1.03 + 4, c[1] + vec[1] * scale * 1.03, lab, color=col, fontsize=9)
for vec, col, lab in [(e, "#ff7f0e", "e ~ a_hat + b_hat"), (f, "#8c564b", "f ~ a_hat - b_hat")]:
    ax.annotate("", xy=(c[0] + vec[0] * scale * 0.95, c[1] + vec[1] * scale * 0.95), xytext=(c[0], c[1]),
                arrowprops=dict(arrowstyle="->", color=col, lw=2.4))
    ax.text(c[0] + vec[0] * scale * 0.95 + 6, c[1] + vec[1] * scale * 0.95 - 10, lab, color=col, fontsize=10)
ax.set_xlim(c[0]-scale*1.35, c[0]+scale*1.35)
ax.set_ylim(c[1]-scale*1.35, c[1]+scale*1.35)
ax.set_title("B. Optimal axes = angle bisectors of unit diagonals", fontsize=12)
ax.legend(loc="upper right", fontsize=9)

fig.suptitle("Geometric interpretation of proper_rect_fit (source-coordinate view)", fontsize=13)
fig.savefig(OUT, dpi=160)
print("saved", OUT)
