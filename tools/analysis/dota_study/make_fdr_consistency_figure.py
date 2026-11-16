"""Val/train FDR consistency figure."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/mnt/d/cx/thired/deimv2_daod/out/dota_study/fdr_sites")
FIG = Path("/mnt/d/cx/thired/deimv2_daod/figures/dota_diagnostics")
v = json.loads((ROOT / "summary_fdr_val_final.json").read_text())["<16"]
t = json.loads((ROOT / "summary_fdr_train_final.json").read_text())["<16"]
modes = ["width", "height", "center", "angle", "w_h", "xywh", "full"]
labels = ["width", "height", "center", "angle", "w+h", "xywh", "full"]
x = np.arange(len(modes)); w = 0.36
fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
ax = axes[0]
vv = [v["variants"][m]["cov50"] * 100 for m in modes]
tt = [t["variants"][m]["cov50"] * 100 for m in modes]
ax.bar(x - w/2, vv, w, label="val", color="#4c72b0")
ax.bar(x + w/2, tt, w, label="train", color="#dd8452")
for i, val in enumerate(vv): ax.text(i - w/2, val + 1, f"{val:.1f}", ha="center", fontsize=7)
for i, val in enumerate(tt): ax.text(i + w/2, val + 1, f"{val:.1f}", ha="center", fontsize=7)
ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8)
ax.set_ylim(0, 105); ax.set_ylabel("coverage@IoU0.5 (%)")
ax.set_title("FDR oracle variants, <16px: val vs train")
ax.legend(); ax.grid(axis="y", alpha=0.3)
ax = axes[1]
metrics = ["pre_gt_med", "l0_gt_med"]
vals_v = [v["angle"][m] for m in metrics]
vals_t = [t["angle"][m] for m in metrics]
x2 = np.arange(2); w2 = 0.35
ax.bar(x2 - w2/2, vals_v, w2, label="val", color="#4c72b0")
ax.bar(x2 + w2/2, vals_t, w2, label="train", color="#dd8452")
for i, val in enumerate(vals_v): ax.text(i - w2/2, val + 0.002, f"{val:.4f}", ha="center", fontsize=7)
for i, val in enumerate(vals_t): ax.text(i + w2/2, val + 0.002, f"{val:.4f}", ha="center", fontsize=7)
ax.set_xticks(x2); ax.set_xticklabels(["pre vs GT", "L0 vs GT"])
ax.set_ylabel("median angle error (rad), matched GT")
ax.set_title("Angle after equivalent-representation matching, <16px")
ax.legend(); ax.grid(axis="y", alpha=0.3)
fig.tight_layout(); fig.savefig(FIG / "fig_fdr_val_train_consistency.png", dpi=150); plt.close(fig)
print("wrote", FIG / "fig_fdr_val_train_consistency.png")
