"""Figures for L0 FDR three-site probe."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/mnt/d/cx/thired/deimv2_daod/out/dota_study/fdr_sites")
FIG = Path("/mnt/d/cx/thired/deimv2_daod/figures/dota_diagnostics")


def load():
    zs = [np.load(p, allow_pickle=True) for p in sorted(ROOT.glob("fdr_val_shard*.npz"))]
    keys = ["short", "ip", "il", "gt_box", "ref_phys", "distance", "pred_corners", "project"]
    out = {}
    for k in keys:
        out[k] = np.concatenate([z[k] for z in zs], axis=0)
    return out


def match_gt_to_ref(ref, gt):
    t1 = (gt[:, 4] + np.pi / 2) % np.pi
    e0 = np.abs(((gt[:, 4] - ref[:, 4] + np.pi / 2) % np.pi) - np.pi / 2)
    e1 = np.abs(((t1 - ref[:, 4] + np.pi / 2) % np.pi) - np.pi / 2)
    swap = e1 < e0
    out = gt.copy()
    out[swap, 2] = gt[swap, 3]
    out[swap, 3] = gt[swap, 2]
    out[swap, 4] = t1[swap]
    return out


def oracle_distance(ref, gt, S):
    wfac = gt[:, 2] / ref[:, 2] - 1.0
    hfac = gt[:, 3] / ref[:, 3] - 1.0
    dx = gt[:, 0] - ref[:, 0]; dy = gt[:, 1] - ref[:, 1]
    d0 = S / 2 * (wfac - 2 * dx / ref[:, 2]); d2 = S / 2 * (wfac + 2 * dx / ref[:, 2])
    d1 = S / 2 * (hfac - 2 * dy / ref[:, 3]); d3 = S / 2 * (hfac + 2 * dy / ref[:, 3])
    dth = S * (((gt[:, 4] - ref[:, 4] + np.pi / 2) % np.pi) - np.pi / 2)
    return np.stack([d0, d1, d2, d3, dth], 1)


def main():
    z = load()
    S = 4.0
    small = z["short"] < 16
    pre = z["ip"] >= 0.5
    lost = pre & small & (z["il"] < 0.5)
    kept = pre & small & (z["il"] >= 0.5)
    probs = np.exp(z["pred_corners"] - z["pred_corners"].max(axis=-1, keepdims=True))
    probs /= probs.sum(axis=-1, keepdims=True)
    gt_match = match_gt_to_ref(z["ref_phys"], z["gt_box"])
    do = oracle_distance(z["ref_phys"], gt_match, S)
    dp = z["distance"]

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    # A: alpha/gamma mean distributions
    ax = axes[0, 0]
    bins = np.arange(33)
    for dim, label, color in [(0, "alpha", "#c44e52"), (2, "gamma", "#4c72b0")]:
        ax.plot(bins, probs[lost, dim].mean(0), color=color, lw=2, label=f"{label} lost")
        ax.plot(bins, probs[kept, dim].mean(0), color=color, lw=1.5, ls="--", label=f"{label} kept")
    ax.set_title("mean softmax distribution, <16px (lost solid / kept dashed)")
    ax.set_xlabel("bin"); ax.set_ylabel("probability"); ax.legend(fontsize=7, ncol=2); ax.grid(alpha=0.25)

    # B: alpha vs gamma predicted distance
    ax = axes[0, 1]
    ax.scatter(dp[lost, 0], dp[lost, 2], s=6, alpha=0.25, c="#c44e52", label=f"lost n={lost.sum()}")
    ax.scatter(dp[kept, 0], dp[kept, 2], s=6, alpha=0.25, c="#4c72b0", label=f"kept n={kept.sum()}")
    lim = [-4.2, 4.2]; ax.plot(lim, lim, "k--", lw=1); ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("predicted alpha"); ax.set_ylabel("predicted gamma")
    ax.set_title("alpha vs gamma: both sides move together (common-mode)")
    ax.legend(fontsize=7); ax.grid(alpha=0.25)

    # C: beta vs delta
    ax = axes[1, 0]
    ax.scatter(dp[lost, 1], dp[lost, 3], s=6, alpha=0.25, c="#c44e52", label="lost")
    ax.scatter(dp[kept, 1], dp[kept, 3], s=6, alpha=0.25, c="#4c72b0", label="kept")
    ax.plot(lim, lim, "k--", lw=1); ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("predicted beta"); ax.set_ylabel("predicted delta")
    ax.set_title("beta vs delta"); ax.legend(fontsize=7); ax.grid(alpha=0.25)

    # D: predicted vs oracle width factor
    ax = axes[1, 1]
    pfac = 1 + (dp[:, 0] + dp[:, 2]) / S
    ofac = 1 + (do[:, 0] + do[:, 2]) / S
    ax.scatter(ofac[lost], pfac[lost], s=6, alpha=0.25, c="#c44e52", label="lost")
    ax.scatter(ofac[kept], pfac[kept], s=6, alpha=0.25, c="#4c72b0", label="kept")
    lo = min(ofac.min(), pfac.min()); hi = max(ofac.max(), pfac.max())
    ax.plot([lo, hi], [lo, hi], "k--", lw=1)
    ax.set_xlabel("oracle width factor"); ax.set_ylabel("predicted width factor")
    ax.set_title("width factor: predicted vs oracle, <16px"); ax.legend(fontsize=7); ax.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(FIG / "fig_fdr_distributions.png", dpi=150); plt.close(fig)
    print("wrote", FIG / "fig_fdr_distributions.png")


if __name__ == "__main__":
    main()
