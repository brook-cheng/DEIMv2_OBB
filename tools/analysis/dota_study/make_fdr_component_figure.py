"""Figures for L0 line343-345 component probe."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/mnt/d/cx/thired/deimv2_daod/out/dota_study/fdr_components")
FIG = Path("/mnt/d/cx/thired/deimv2_daod/figures/dota_diagnostics")
s = json.loads((ROOT / "summary_fdr_components_val.json").read_text())

fig, axes = plt.subplots(2, 2, figsize=(12, 9))
# feature norms
ax = axes[0, 0]
vals = [s["feature"]["lost"]["norm_mean"], s["feature"]["kept"]["norm_mean"]]
ax.bar(["lost", "kept"], vals, color=["#c44e52", "#4c72b0"])
for i, v in enumerate(vals): ax.text(i, v + 0.03, f"{v:.2f}", ha="center", fontsize=8)
ax.set_ylabel("mean feature norm"); ax.set_title("L0 head_input feature norm")
ax.grid(axis="y", alpha=0.3)

# head swap errors
ax = axes[0, 1]
hs = s["head_swap"]
layers = sorted(hs, key=lambda x: int(x))
x = np.arange(len(layers)); w = 0.36
ax.bar(x - w/2, [hs[l]["w_err_lost"] for l in layers], w, label="w err (lost)")
ax.bar(x + w/2, [hs[l]["h_err_lost"] for l in layers], w, label="h err (lost)")
ax.set_xticks(x); ax.set_xticklabels(layers)
ax.set_xlabel("head layer applied to L0 features"); ax.set_ylabel("median mode error")
ax.set_title("Head-swap diagnostic (different layer roles)")
ax.legend(fontsize=7); ax.grid(axis="y", alpha=0.3)

# geometry errors
ax = axes[1, 0]
groups = ["<16", "16-32", ">=32"]
x = np.arange(3); w = 0.36
ax.bar(x - w/2, [s["geometry"][g]["w_err"] for g in groups], w, label="w err", color="#4c72b0")
ax.bar(x + w/2, [s["geometry"][g]["h_err"] for g in groups], w, label="h err", color="#dd8452")
ax.set_xticks(x); ax.set_xticklabels(groups)
ax.set_xlabel("GT short side"); ax.set_ylabel("median mode error")
ax.set_title("Head0 mode error by size"); ax.legend(fontsize=7); ax.grid(axis="y", alpha=0.3)

# target mode vs predicted mode by size
ax = axes[1, 1]
x = np.arange(3); w = 0.26
ax.bar(x - w, [s["target_mode"][g]["w_median"] for g in groups], w, label="target w", color="#55a868")
ax.bar(x, [s["target_mode"][g]["h_median"] for g in groups], w, label="target h", color="#8172b2")
ax.bar(x + w, [s["geometry"][g]["w_err"] for g in groups], w, label="pred w err", color="#4c72b0")
ax.set_xticks(x); ax.set_xticklabels(groups)
ax.set_xlabel("GT short side"); ax.set_ylabel("median distance")
ax.set_title("Target mode vs head0 w error"); ax.legend(fontsize=7); ax.grid(axis="y", alpha=0.3)
fig.tight_layout(); fig.savefig(FIG / "fig_fdr_component_results.png", dpi=150); plt.close(fig)
print("wrote", FIG / "fig_fdr_component_results.png")
