"""Evidence figures: lost/success examples and model-probe schematic."""
from __future__ import annotations

import math
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

BASE = Path("/mnt/d/cx/thired/deimv2_daod")
FIG = BASE / "figures/dota_diagnostics"
VIS = BASE / "out/dota_study/evidence_vis"
FIG.mkdir(parents=True, exist_ok=True)


def montage(files, title, out_name, cols=3, figsize=(15, 10)):
    files = [f for f in files if Path(f).exists()]
    rows = math.ceil(len(files) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=figsize)
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for ax, f in zip(axes, files):
        im = cv2.imread(str(f))
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        ax.imshow(im)
        ax.set_title(Path(f).stem, fontsize=8)
    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    fig.savefig(FIG / out_name, dpi=150)
    plt.close(fig)
    print("wrote", FIG / out_name)


lost = sorted(VIS.glob("lost_*.png"))
succ = sorted(VIS.glob("success_*.png"))
montage(lost, "Encoder-covered GT lost after decoder layer 0 (green GT / blue encoder ref / red lost ref / yellow L0 box)",
        "fig_evidence_lost_cases.png", cols=3, figsize=(15, 10))
montage(succ, "Successful examples: encoder and L0 both cover the small GT",
        "fig_evidence_success_cases.png", cols=3, figsize=(15, 5))

# schematic
fig, ax = plt.subplots(figsize=(14, 5.5))
ax.set_xlim(0, 14); ax.set_ylim(0, 5.5); ax.axis("off")


def box(x, y, w, h, text, color="#dfe8f3", ec="#4c72b0"):
    b = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08", fc=color, ec=ec, lw=2)
    ax.add_patch(b)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9)


def arrow(x1, y1, x2, y2, color="#555555"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="->", mutation_scale=14, color=color, lw=1.8))


box(0.2, 2.2, 1.9, 1.1, "Backbone\nDINOv3 ViT-S/16+", "#eef2f7")
box(2.4, 2.2, 2.0, 1.1, "HybridEncoder\nP3 / P4 / P5", "#eef2f7")
box(4.7, 2.2, 2.2, 1.1, "enc_score_head\n+ top-300 tokens", "#eaf3ea")
box(7.2, 2.2, 2.1, 1.1, "encoder reference\nboxes (blue)", "#dbe9f7", ec="#1f5fbf")
box(9.8, 2.2, 2.0, 1.1, "Decoder layer 0\nMSDeformAttn + FDR", "#fcefd9", ec="#b06a00")
box(12.1, 2.2, 1.7, 1.1, "decoder L0 box\n(yellow)", "#fff2cc", ec="#b8860b")
arrow(2.1, 2.75, 2.4, 2.75); arrow(4.4, 2.75, 4.7, 2.75)
arrow(6.9, 2.75, 7.2, 2.75); arrow(9.3, 2.75, 9.8, 2.75); arrow(11.8, 2.75, 12.1, 2.75)

ax.text(8.25, 3.8, "A: probe = selected 300 refs\n(valid-mask path, exact match)", ha="center", fontsize=8, color="#1f5fbf")
ax.annotate("", xy=(8.25, 3.3), xytext=(8.25, 3.65), arrowprops=dict(arrowstyle="->", color="#1f5fbf", lw=1.5))
ax.text(10.8, 3.8, "B: probe = same query's L0 box", ha="center", fontsize=8, color="#b06a00")
ax.annotate("", xy=(10.8, 3.3), xytext=(10.8, 3.65), arrowprops=dict(arrowstyle="->", color="#b06a00", lw=1.5))

ax.text(0.2, 1.2, "Key code paths:", fontsize=10, weight="bold")
lines = [
    "engine/deim/deim_decoder.py:947-969  encoder top-k / reference boxes (valid_mask * memory at :958)",
    "engine/deim/deim_decoder.py:304-423  decoder layer loop; L0 inter_ref_bbox at :400-412; collected at :414-418",
    "engine/deim/deim_decoder.py:1002-1039 _select_topk (default: topk of max class score)",
    "tools/analysis/dota_study/dota_encoder_topk.py:117-128  probe reconstruction of encoder reference boxes",
    "tools/analysis/dota_study/vis_encoder_decoder_boxes.py  same-query ref vs L0 visualization",
]
for i, s in enumerate(lines):
    ax.text(0.2, 0.9 - i * 0.18, s, fontsize=7.5, family="monospace")
fig.tight_layout()
fig.savefig(FIG / "fig_encoder_decoder_process_schematic.png", dpi=150)
plt.close(fig)
print("wrote", FIG / "fig_encoder_decoder_process_schematic.png")
