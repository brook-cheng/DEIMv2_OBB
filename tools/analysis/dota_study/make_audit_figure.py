"""Audit figure: encoder-covered GTs and how many survive decoder layer 0 / final."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

FIG = Path("/mnt/d/cx/thired/deimv2_daod/figures/dota_diagnostics")
FIG.mkdir(parents=True, exist_ok=True)

small = {"enc_ok": 25225, "l0_ok": 13599, "final_ok": 13823, "l0_lost": 11626, "recovered": 430}
allg = {"enc_ok": 56180, "l0_ok": 38989, "final_ok": 39101, "l0_lost": 17191, "recovered": 705}

fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
ax = axes[0]
labels = ["encoder-covered\n(reference)", "decoder L0", "decoder final"]
for i, t in enumerate([small, allg]):
    n = t["enc_ok"]
    vals = [100.0, t["l0_ok"] / n * 100, t["final_ok"] / n * 100]
    x = np.arange(3) + (i - 0.5) * 0.35
    ax.bar(x, vals, 0.35, label=("<16 px" if i == 0 else "all GT"), color=["#55a868", "#c44e52"][i])
    for xi, v in zip(x, vals):
        ax.text(xi, v + 1, f"{v:.1f}", ha="center", fontsize=8)
ax.set_xticks(np.arange(3)); ax.set_xticklabels(labels, fontsize=9)
ax.set_ylabel("% of encoder-covered GT"); ax.set_ylim(0, 110)
ax.set_title("Coverage survival among encoder-covered GTs")
ax.legend(); ax.grid(axis="y", alpha=0.3)

ax = axes[1]
for i, t in enumerate([small, allg]):
    n = t["enc_ok"]
    lost = t["l0_lost"] / n * 100
    nonlost = 100 - lost
    rec = t["recovered"] / n * 100
    x = np.arange(2) + (i - 0.5) * 0.35
    ax.bar(x, [nonlost, lost], 0.35, label=("<16 px" if i == 0 else "all GT"),
           color=["#55a868", "#c44e52"][i])
    ax.text(x[0], nonlost + 1, f"{nonlost:.1f}", ha="center", fontsize=8)
    ax.text(x[1], lost + 1, f"{lost:.1f}", ha="center", fontsize=8)
ax.set_xticks(np.arange(2)); ax.set_xticklabels(["covered at L0", "lost at L0"], fontsize=9)
ax.set_ylabel("% of encoder-covered GT"); ax.set_title("Loss at decoder layer 0")
ax.grid(axis="y", alpha=0.3)
fig.suptitle("Encoder-to-decoder transition: 46.1% of encoder-covered <16px GTs are lost at layer 0; only ~3.7% of those recover", fontsize=10)
fig.tight_layout()
fig.savefig(FIG / "fig_encoder_decoder_transition.png", dpi=150)
print("wrote", FIG / "fig_encoder_decoder_transition.png")
