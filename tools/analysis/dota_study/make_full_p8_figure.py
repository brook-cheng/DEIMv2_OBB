"""Figures for full val/train P8/P9 report."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/mnt/d/cx/thired/deimv2_daod/out/dota_study/full_20261116")
FIG = Path("/mnt/d/cx/thired/deimv2_daod/figures/dota_diagnostics")
s = json.loads((ROOT / "summary_full.json").read_text())
val, train = s["val"], s["train"]

# panel A: pre->L0 loss rate by size
groups = ["<16", "16-32", "32-96", ">=96"]
val_rate = [100 * val["P8a"][g]["n_lost"] / (val["P8a"][g]["n_lost"] + val["P8a"][g]["n_kept"]) for g in groups]
tr_rate = [100 * train["P8a"][g]["n_lost"] / (train["P8a"][g]["n_lost"] + train["P8a"][g]["n_kept"]) for g in groups]
x = np.arange(len(groups)); w = 0.36
fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
ax = axes[0]
ax.bar(x - w / 2, val_rate, w, label="val", color="#4c72b0")
ax.bar(x + w / 2, tr_rate, w, label="train", color="#dd8452")
for i, v in enumerate(val_rate): ax.text(i - w / 2, v + 1, f"{v:.1f}", ha="center", fontsize=7)
for i, v in enumerate(tr_rate): ax.text(i + w / 2, v + 1, f"{v:.1f}", ha="center", fontsize=7)
ax.set_xticks(x); ax.set_xticklabels(groups); ax.set_ylabel("pre→L0 lost rate (%)")
ax.set_title("pre-covered → L0 lost, t=0.5"); ax.legend(); ax.grid(axis="y", alpha=0.3)

# panel B: lost component medians
metrics = ["ab_logw", "ab_logh"]
x = np.arange(len(metrics)); w = 0.36
ax = axes[1]
for j, (name, color) in enumerate([("val", "#4c72b0"), ("train", "#dd8452")]):
    vals = [s[name]["P8a"]["<16"][f"lost_{m}"] for m in metrics]
    ax.bar(x + (j - 0.5) * w, vals, w, label=name, color=color)
    for i, v in enumerate(vals): ax.text(i + (j - 0.5) * w, v + 0.02, f"{v:.2f}", ha="center", fontsize=7)
ax.set_xticks(x); ax.set_xticklabels(["|Δlog w|", "|Δlog h|"])
ax.set_ylabel("median of lost cases"); ax.set_title("P8a: <16px lost size drift")
ax.legend(); ax.grid(axis="y", alpha=0.3)

# panel C: P8b counterfactual coverage
modes = ["pre", "l0", "pre_xywh_l0_angle", "l0_xywh_pre_angle"]
labels = ["pre", "L0", "pre xywh\n+ L0 angle", "L0 xywh\n+ pre angle"]
x = np.arange(len(modes)); w = 0.36
ax = axes[2]
for j, (name, color) in enumerate([("val", "#4c72b0"), ("train", "#dd8452")]):
    vals = [s[name]["P8b"]["<16"][m] for m in modes]
    ax.bar(x + (j - 0.5) * w, vals, w, label=name, color=color)
    for i, v in enumerate(vals): ax.text(i + (j - 0.5) * w, v + 1, f"{v:.1f}", ha="center", fontsize=7)
ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8)
ax.set_ylabel("coverage@IoU0.5 (%)"); ax.set_title("P8b: <16px counterfactual coverage")
ax.set_ylim(0, 105); ax.legend(); ax.grid(axis="y", alpha=0.3)
fig.tight_layout(); fig.savefig(FIG / "fig_p8_full_val_train.png", dpi=150); plt.close(fig)
print("wrote", FIG / "fig_p8_full_val_train.png")
