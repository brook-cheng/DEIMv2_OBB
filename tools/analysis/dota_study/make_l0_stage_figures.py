"""Figures for encoder→decoder pre_bboxes stage decomposition."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

FIG = Path("/mnt/d/cx/thired/deimv2_daod/figures/dota_diagnostics")
FIG.mkdir(parents=True, exist_ok=True)

# Stage coverage at t=0.5 among encoder-covered GTs
labels = ["encoder ref", "pre_bboxes\n(L0 init)", "inter_ref_bbox\n(L0 FDR)", "final"]
small = [100.0, 82.4, 52.4, 53.0]
med = [100.0, 93.6, 80.1, 80.2]
x = np.arange(len(labels))
fig, ax = plt.subplots(figsize=(9, 4.8))
ax.plot(x, small, "o-", label="<16 px (n=25,225)", color="#c44e52", lw=2)
ax.plot(x, med, "s-", label="≥16 px (n=30,955)", color="#4c72b0", lw=2)
for i, v in enumerate(small):
    ax.text(i, v + 1.5, f"{v:.1f}", ha="center", fontsize=8, color="#c44e52")
for i, v in enumerate(med):
    ax.text(i, v - 4.0, f"{v:.1f}", ha="center", fontsize=8, color="#4c72b0")
ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
ax.set_ylabel("coverage@IoU0.5 among encoder-covered GT (%)")
ax.set_ylim(40, 105)
ax.set_title("Same-query stage coverage: encoder → L0 pre_bboxes → L0 inter_ref_bbox → final")
ax.grid(alpha=0.3); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "fig_l0_stage_coverage.png", dpi=150); plt.close(fig)

# Flow diagram
fig, ax = plt.subplots(figsize=(16, 7.2))
ax.set_xlim(0, 16); ax.set_ylim(0, 7.2); ax.axis("off")


def box(x, y, w, h, text, color="#eef2f7", ec="#4c72b0", fs=8):
    b = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06", fc=color, ec=ec, lw=1.5)
    ax.add_patch(b)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)


def arrow(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="->", mutation_scale=12, lw=1.5, color="#444"))


box(0.2, 4.8, 2.2, 1.1, "HybridEncoder\nP3 128² / P4 64² / P5 32²\nC=256", "#eef2f7")
box(2.8, 4.8, 2.2, 1.1, "_get_encoder_input\nflatten + concat\n21504 tokens", "#eef2f7")
box(5.4, 4.8, 2.2, 1.1, "valid_mask*memory\nanchors[21504,5]\n(enc_score_head)", "#eaf3ea")
box(8.0, 4.8, 2.2, 1.1, "top-300 tokens\nmemory[300,256]\nanchors[300,5]", "#eaf3ea")
box(10.6, 4.8, 2.2, 1.1, "enc_bbox_head\nMLP 256→256→5\nref_unact[300,5]", "#dbe9f7", "#1f5fbf")
box(13.2, 4.8, 2.4, 1.1, "decoder init\ncontent[300,256]\nref_points[300,5]", "#dbe9f7", "#1f5fbf")

box(13.2, 2.9, 2.4, 1.0, "L0 self-attn + cross-attn\nMSDeformAttn 3 levels\npoints [3,6,3]", "#fff2cc", "#b8860b")
box(10.4, 2.9, 2.3, 1.0, "pre_bbox_head + pre_angle_head\npre_bboxes[300,5]\n(4D + angle branch)", "#fff2cc", "#b8860b")
box(7.4, 2.9, 2.3, 1.0, "dec_bbox_head + dec_angle_head\n5×33 distribution\n(decoupled angle)", "#fcefd9", "#b06a00")
box(4.4, 2.9, 2.3, 1.0, "Integral + distance2bbox_obb\ninter_ref_bbox[300,5]\n(L0 FDR box)", "#fcefd9", "#b06a00")
box(1.2, 2.9, 2.4, 1.0, "layers 1–5\nfinal box", "#eef2f7")

arrow(2.4, 5.35, 2.8, 5.35); arrow(5.0, 5.35, 5.4, 5.35); arrow(7.6, 5.35, 8.0, 5.35)
arrow(10.2, 5.35, 10.6, 5.35); arrow(12.8, 5.35, 13.2, 5.35)
arrow(14.4, 4.8, 14.4, 3.9)
arrow(13.2, 3.4, 12.7, 3.4); arrow(10.4, 3.4, 9.7, 3.4); arrow(7.4, 3.4, 6.7, 3.4); arrow(4.4, 3.4, 3.6, 3.4)

ax.text(11.55, 4.55, "A: encoder refs", fontsize=9, color="#1f5fbf", ha="center")
ax.text(11.55, 2.55, "B: L0 pre_bboxes", fontsize=9, color="#b06a00", ha="center")
ax.text(8.55, 2.55, "C: L0 FDR/inter_ref_bbox", fontsize=9, color="#b06a00", ha="center")
ax.text(1.2, 6.5, "Same-query coverage@IoU0.5 among encoder-covered <16px GTs:", fontsize=9, weight="bold")
ax.text(1.2, 6.2, "encoder 100% → pre_bboxes 82.4% → inter_ref_bbox 52.4% → final 53.0%; biggest loss is pre_bboxes→inter_ref_bbox (−30.0 pts net)",
        fontsize=8.5, color="#8a2f2f")
ax.text(1.2, 0.9, "Probe result (full val, n=25,225 encoder-covered <16px; threshold 0.5):\n"
                  "encoder→pre_bboxes net loss 17.6%; pre_bboxes→inter_ref_bbox net loss 30.0%; inter_ref_bbox→final net loss ~0.",
        fontsize=8.5)
fig.tight_layout(); fig.savefig(FIG / "fig_l0_stage_flow.png", dpi=150); plt.close(fig)
print("wrote stage figures")
