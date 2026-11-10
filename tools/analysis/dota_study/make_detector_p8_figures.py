"""Figures for detector variants and P8/P9 results."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FIG = Path("/mnt/d/cx/thired/deimv2_daod/figures/dota_diagnostics")
OUT = Path("/mnt/d/cx/thired/deimv2_daod/out/dota_study")

# detector variants
variants = [("enc", "encoder-only"), ("pre", "pre-only"), ("hybrid", "hybrid"), ("base", "FDR baseline")]
vals = {}
for v, name in variants:
    d = json.loads((OUT / f"detector_variants_full/eval_{v}.json").read_text())
    vals[v] = (d["best"]["mAP50"] * 100, d["best"]["mAP75"] * 100)
x = np.arange(len(variants)); w = 0.36
fig, ax = plt.subplots(figsize=(8.5, 4.6))
ax.bar(x - w / 2, [vals[v][0] for v, _ in variants], w, label="mAP50", color="#4c72b0")
ax.bar(x + w / 2, [vals[v][1] for v, _ in variants], w, label="mAP75", color="#dd8452")
for i, (v, _) in enumerate(variants):
    ax.text(i - w / 2, vals[v][0] + 0.6, f"{vals[v][0]:.1f}", ha="center", fontsize=8)
    ax.text(i + w / 2, vals[v][1] + 0.6, f"{vals[v][1]:.1f}", ha="center", fontsize=8)
ax.set_xticks(x); ax.set_xticklabels([n for _, n in variants], rotation=15)
ax.set_ylabel("AP (%)"); ax.set_title("Detector variants: patch-level AP50 / AP75")
ax.legend(); ax.grid(axis="y", alpha=0.3)
fig.tight_layout(); fig.savefig(FIG / "fig_detector_variants.png", dpi=150); plt.close(fig)

# P8 subset components/counterfactual
rows = json.loads((OUT / "p8_p9_subset.json").read_text())
small_all = [r for r in rows if r["short"] < 16]
small = [r for r in small_all if r["ip"] >= 0.5]
lost = [r for r in small if r["il"] < 0.5]
kept = [r for r in small if r["il"] >= 0.5]
metrics = ["dc", "logw", "logh", "dtheta"]
labels = ["Δcenter", "|Δlog w|", "|Δlog h|", "Δθ"]
lost_med = [np.median([abs(r[m]) if m != "dc" else r[m] for r in lost]) for m in metrics]
kept_med = [np.median([abs(r[m]) if m != "dc" else r[m] for r in kept]) for m in metrics]
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
ax = axes[0]
x = np.arange(len(metrics)); w = 0.36
ax.bar(x - w / 2, lost_med, w, label=f"pre→L0 lost (n={len(lost)})", color="#c44e52")
ax.bar(x + w / 2, kept_med, w, label=f"pre→L0 kept (n={len(kept)})", color="#55a868")
ax.set_xticks(x); ax.set_xticklabels(labels)
ax.set_ylabel("median |delta|")
ax.set_title("P8a: pre→L0 component drift, <16px (subset)")
ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)
ax = axes[1]
modes = ["pre", "l0", "pre_xywh_l0_angle", "l0_xywh_pre_angle"]
cov = [np.mean([r["cf"][m] >= 0.5 for r in small_all]) * 100 for m in modes]
ax.bar(np.arange(len(modes)), cov, color=["#dd8452", "#c44e52", "#55a868", "#4c72b0"])
for i, v in enumerate(cov):
    ax.text(i, v + 1, f"{v:.1f}", ha="center", fontsize=8)
ax.set_xticks(np.arange(len(modes))); ax.set_xticklabels(modes, rotation=20, ha="right", fontsize=8)
ax.set_ylabel("coverage@IoU0.5 (%)")
ax.set_title("P8b: head counterfactual, <16px (subset)")
ax.grid(axis="y", alpha=0.3)
fig.tight_layout(); fig.savefig(FIG / "fig_p8_p9_summary.png", dpi=150); plt.close(fig)
print("wrote figures")
