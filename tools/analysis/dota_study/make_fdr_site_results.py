"""Bar chart for L0 FDR site variants (val)."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/mnt/d/cx/thired/deimv2_daod/out/dota_study/fdr_sites")
FIG = Path("/mnt/d/cx/thired/deimv2_daod/figures/dota_diagnostics")
s = json.loads((ROOT / "summary_fdr_sites.json").read_text())
d = s["<16"]
modes = ["pred", "width", "height", "center", "angle", "w_h", "xywh", "full"]
# pred is not in variants; use baseline conversions
vals_all = []
vals_pre = []
vals_lost = []
for m in modes:
    if m == "pred":
        vals_all.append(d["l0_cov_given_pre"] * d["pre_cov"] * 100)  # not ideal; skip in plot
        vals_pre.append(d["l0_cov_given_pre"] * 100)
        vals_lost.append(0.0)
    else:
        v = d["variants"][m]
        vals_all.append(v["cov50"] * 100); vals_pre.append(v["cov50_pre"] * 100); vals_lost.append(v["cov50_lost"] * 100)
labels = ["L0\npred", "width", "height", "center", "angle", "w+h", "xywh", "full"]
x = np.arange(len(labels)); w = 0.27
fig, axes = plt.subplots(1, 2, figsize=(15, 4.8))
ax = axes[0]
ax.bar(x - w, vals_pre, w, label="pre-covered", color="#4c72b0")
ax.bar(x, vals_lost, w, label="lost-only", color="#c44e52")
for i, v in enumerate(vals_lost):
    ax.text(i, v + 1, f"{v:.1f}", ha="center", fontsize=7)
ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8)
ax.set_ylabel("coverage@IoU0.5 (%)"); ax.set_ylim(0, 105)
ax.set_title("L0 FDR oracle variants, <16px (val)")
ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)

# angle matching effect
ax = axes[1]
raw = [0.4214, 1.5333]
matched = [0.0547, 0.0361]
x2 = np.arange(2); w2 = 0.35
ax.bar(x2 - w2/2, raw, w2, label="raw GT representation", color="#c44e52")
ax.bar(x2 + w2/2, matched, w2, label="matched representation", color="#55a868")
for i, v in enumerate(raw): ax.text(i - w2/2, v + 0.02, f"{v:.3f}", ha="center", fontsize=7)
for i, v in enumerate(matched): ax.text(i + w2/2, v + 0.02, f"{v:.3f}", ha="center", fontsize=7)
ax.set_xticks(x2); ax.set_xticklabels(["all <16px", "lost <16px"])
ax.set_ylabel("median angular error (rad)")
ax.set_title("GT orientation representation matters")
ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)
fig.tight_layout(); fig.savefig(FIG / "fig_fdr_site_results.png", dpi=150); plt.close(fig)
print("wrote", FIG / "fig_fdr_site_results.png")
