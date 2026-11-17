"""Attention boundary figure for E1.5."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/mnt/d/cx/thired/deimv2_daod/out/dota_study/fdr_components")
FIG = Path("/mnt/d/cx/thired/deimv2_daod/figures/dota_diagnostics/fig_fdr_attention_stages.png")
s = json.loads((ROOT / "summary_fdr_attention.json").read_text())
lost, kept = s["lost_stats"], s["kept_stats"]
fig, axes = plt.subplots(2, 2, figsize=(12, 9))

# norm by stage (exclude huge self-attn raw scale; show n1/ca/gw/n3)
ax = axes[0, 0]
keys = [("n_n1", "norm1"), ("n_ca", "cross"), ("n_gw", "gateway"), ("n_n3", "head_in")]
x = np.arange(len(keys)); w = 0.36
ax.bar(x - w/2, [lost[k] for k, _ in keys], w, label="lost")
ax.bar(x + w/2, [kept[k] for k, _ in keys], w, label="kept")
ax.set_xticks(x); ax.set_xticklabels([n for _, n in keys]); ax.set_ylabel("feature norm")
ax.set_title("L0 stage norms"); ax.legend(fontsize=7); ax.grid(axis="y", alpha=0.3)

# cosines
ax = axes[0, 1]
keys = [("cos_n1_ca", "n1-cross"), ("cos_n1_n3", "n1-head"), ("cos_ca_n3", "cross-head"), ("cos_gw_n3", "gateway-head")]
x = np.arange(len(keys))
ax.bar(x - w/2, [lost[k] for k, _ in keys], w, label="lost")
ax.bar(x + w/2, [kept[k] for k, _ in keys], w, label="kept")
ax.set_xticks(x); ax.set_xticklabels([n for _, n in keys], rotation=20, fontsize=7)
ax.set_ylabel("cosine"); ax.set_title("L0 stage direction"); ax.legend(fontsize=7); ax.grid(axis="y", alpha=0.3)

# residual norms
ax = axes[1, 0]
r = s["residual"]
keys = [("self_res_median", "self"), ("cross_res_median", "cross"), ("head_res_median", "head")]
x = np.arange(len(keys))
ax.bar(x - w/2, [r["lost"][k] for k, _ in keys], w, label="lost")
ax.bar(x + w/2, [r["kept"][k] for k, _ in keys], w, label="kept")
ax.set_xticks(x); ax.set_xticklabels([n for _, n in keys]); ax.set_ylabel("median residual norm")
ax.set_title("L0 residual norms"); ax.legend(fontsize=7); ax.grid(axis="y", alpha=0.3)

# target/head mode reference (from component summary)
c = json.loads((ROOT / "summary_fdr_components_val.json").read_text())
ax = axes[1, 1]
labels = ["head0 lost", "head0 kept", "target <16"]
vals = [c["head_swap"]["0"]["w_err_lost"], c["head_swap"]["0"]["w_err_kept"],
        c["target_mode"]["<16"]["w_median"]]
ax.bar(labels, vals, color=["#c44e52", "#4c72b0", "#55a868"])
for i, v in enumerate(vals): ax.text(i, v + (0.1 if v >= 0 else -0.25), f"{v:.2f}", ha="center", fontsize=8)
ax.axhline(0, color="black", lw=0.8); ax.set_ylabel("mode w"); ax.set_title("Head0 mode vs target")
ax.grid(axis="y", alpha=0.3)
fig.tight_layout(); fig.savefig(FIG, dpi=150); plt.close(fig)
print("wrote", FIG)
