"""Threshold/layer/aspect figures for final FDR report."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/mnt/d/cx/thired/deimv2_daod/out/dota_study/fdr_sites")
FIG = Path("/mnt/d/cx/thired/deimv2_daod/figures/dota_diagnostics")
th = json.loads((ROOT / "summary_fdr_threshold.json").read_text())
lay = json.loads((ROOT / "summary_fdr_layers.json").read_text())
val = json.loads((ROOT / "summary_fdr_val_final.json").read_text())
tr = json.loads((ROOT / "summary_fdr_train_final.json").read_text())

fig, axes = plt.subplots(1, 3, figsize=(18, 5.4), constrained_layout=True)
# threshold
ax = axes[0]
ts = ["0.3", "0.5", "0.7"]
all_rate = [th[t]["lost_rate"] * 100 for t in ts]
small_rate = [th[t]["small_lost_rate"] * 100 for t in ts]
x = np.arange(3); w = 0.36
ax.bar(x - w / 2, all_rate, w, label="all GT", color="#4c72b0")
ax.bar(x + w / 2, small_rate, w, label="<16px", color="#c44e52")
for i, v in enumerate(all_rate): ax.text(i - w / 2, v + 1, f"{v:.1f}", ha="center", fontsize=7)
for i, v in enumerate(small_rate): ax.text(i + w / 2, v + 1, f"{v:.1f}", ha="center", fontsize=7)
ax.set_xticks(x); ax.set_xticklabels(["0.3", "0.5", "0.7"])
ax.set_xlabel("IoU threshold"); ax.set_ylabel("pre→L0 lost rate (%)")
ax.set_title("Threshold robustness (val)"); ax.legend(); ax.grid(axis="y", alpha=0.3)

# layerwise small pre coverage
ax = axes[1]
layers = [str(i) for i in range(lay["layers"])]
cov = [lay["per_layer"][l]["cov_small_pre"] * 100 for l in layers]
ax.plot(np.arange(len(layers)), cov, "o-", color="#4c72b0")
for i, v in enumerate(cov): ax.text(i, v + 0.2, f"{v:.2f}", ha="center", fontsize=7)
ax.set_xticks(np.arange(len(layers))); ax.set_xticklabels(layers)
ax.set_xlabel("decoder layer"); ax.set_ylabel("coverage@0.5 (%)")
ax.set_title("Layerwise FDR coverage, <16px pre-covered (val)"); ax.grid(alpha=0.3)

# aspect lost rate val/train
ax = axes[2]
bins = ["<1.5", "1.5-3", ">=3"]
vv = [val["<16"]["aspect_bins"][b]["lost_rate"] * 100 for b in bins]
tt = [tr["<16"]["aspect_bins"][b]["lost_rate"] * 100 for b in bins]
x = np.arange(3); w = 0.36
ax.bar(x - w / 2, vv, w, label="val", color="#4c72b0")
ax.bar(x + w / 2, tt, w, label="train", color="#dd8452")
for i, v in enumerate(vv): ax.text(i - w / 2, v + 1, f"{v:.1f}", ha="center", fontsize=7)
for i, v in enumerate(tt): ax.text(i + w / 2, v + 1, f"{v:.1f}", ha="center", fontsize=7)
ax.set_xticks(x); ax.set_xticklabels(bins)
ax.set_xlabel("GT aspect ratio"); ax.set_ylabel("pre→L0 lost rate (%)")
ax.set_title("Aspect stratification, <16px"); ax.legend(); ax.grid(axis="y", alpha=0.3)
fig.savefig(FIG / "fig_fdr_threshold_layers_aspect.png", dpi=150); plt.close(fig)
print("wrote", FIG / "fig_fdr_threshold_layers_aspect.png")
