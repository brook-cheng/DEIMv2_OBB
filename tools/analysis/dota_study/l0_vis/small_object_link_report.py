"""Small-object linkage report: translate the accepted L0 diagnostics into
tables/figures that connect the findings to small-object localization
degradation.

This is a READ-ONLY/analysis-only script: it uses the existing unified val NPZ
(no re-inference, no training) and the already-produced v1_metrics.json /
v5_groups.json.  It introduces no new evaluation protocol and no new claims
beyond the accepted execution report (review 20261120_1531); the only addition
is a descriptive decomposition of the L0 IoU loss into the w/h size errors
already measured in V1.

Outputs (out/dota_study/l0_vis/):
  small_object_summary.json
  so_chain.png
  so_lost_by_size.png
  so_iou_ecdf.png
  so_mode_decomposition.png
  so_class.png
  so_v5_by_size.png
"""
from __future__ import annotations

import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch  # noqa: E402

from common import (  # noqa: E402
    OUT_DIR, load_frozen_config, load_val_unified, make_sets, match_gt,
    mode_targets, gt_geometry,
)

C_PRE = "#9aa0a6"
C_L0 = "#1f77b4"
C_LOST = "#d62728"
C_KEEP = "#2ca02c"
COLORS = {"I1_readout_shift": "#1f77b4", "I2_l2_normalize": "#ff7f0e",
          "I3_zero_topk16": "#2ca02c"}
LABELS = {"I1_readout_shift": "I1 readout shift", "I2_l2_normalize": "I2 L2 normalize",
          "I3_zero_topk16": "I3 zero top-16"}


def bin_setup(cfg):
    edges = np.asarray(cfg["v1"]["short_bins_px"], dtype=np.float64)
    labels = [f">={int(edges[i])}" if edges[i + 1] > 1e8 else f"[{int(edges[i])},{int(edges[i+1])})"
              for i in range(len(edges) - 1)]
    return edges, labels


def bin_idx(values, edges):
    return np.clip(np.searchsorted(edges, values, side="right") - 1, 0, len(edges) - 2)


def ecdf(x):
    xs = np.sort(np.asarray(x, dtype=np.float64))
    ys = np.arange(1, len(xs) + 1) / len(xs)
    return xs, ys


def main():
    cfg = load_frozen_config()
    z = load_val_unified()
    sets = make_sets(z)
    pre, lost, kept = sets["pre"], sets["lost"], sets["kept"]
    idx = np.where(pre)[0]
    n_pre = int(pre.sum())

    gtm, _ = match_gt(z["pre_box"], z["gt_box"])
    short, aspect = gt_geometry(gtm)
    tw, th = mode_targets(z["pre_box"], gtm)
    pw = z["distance"][:, 0] + z["distance"][:, 2]
    ph = z["distance"][:, 1] + z["distance"][:, 3]
    ew, eh = pw - tw, ph - th
    il, ip = z["il"].astype(np.float64), z["ip"].astype(np.float64)
    cls = np.asarray(z["cls"])

    # predicted / GT size ratio (per row), from the mode targets:
    #   w_pred = pre_w*(1+pred_mode/4), w_gt = pre_w*(1+target_mode/4)
    rw = (1 + pw / 4.0) / (1 + tw / 4.0)
    rh = (1 + ph / 4.0) / (1 + th / 4.0)
    size_only_iou = np.minimum(rw, 1) / np.maximum(rw, 1) * np.minimum(rh, 1) / np.maximum(rh, 1)

    edges, labels = bin_setup(cfg)
    sb = bin_idx(short, edges)
    v1m = json.loads((OUT_DIR / "v1_metrics.json").read_text(encoding="utf-8"))
    trends = v1m["trends_by_short"]

    # ------------------------------------------------------------------ tables
    by_bin = []
    for i, lab in enumerate(labels):
        m = pre & (sb == i)
        n = int(m.sum())
        if n == 0:
            continue
        ml = lost & (sb == i)
        mk = kept & (sb == i)
        w_ci = trends.get("w_err", {}).get(lab, {})
        h_ci = trends.get("h_err", {}).get(lab, {})
        by_bin.append({
            "bin": lab,
            "n": n,
            "n_lost": int(ml.sum()),
            "lost_rate": float(lost[m].mean()),
            "pre_cov05": float((ip[m] >= 0.5).mean()),
            "l0_cov05": float((il[m] >= 0.5).mean()),
            "d_cov05_pp": float((il[m] >= 0.5).mean() - (ip[m] >= 0.5).mean()) * 100,
            "pre_cov075": float((ip[m] >= 0.75).mean()),
            "l0_cov075": float((il[m] >= 0.75).mean()),
            "d_cov075_pp": float((il[m] >= 0.75).mean() - (ip[m] >= 0.75).mean()) * 100,
            "mean_iou_pre": float(ip[m].mean()),
            "mean_iou_l0": float(il[m].mean()),
            "mean_d_iou": float((il[m] - ip[m]).mean()),
            "w_err_mean": float(ew[m].mean()),
            "w_err_median": float(np.median(ew[m])),
            "w_err_ci_lo": float(w_ci.get("ci_lo", np.nan)),
            "w_err_ci_hi": float(w_ci.get("ci_hi", np.nan)),
            "h_err_mean": float(eh[m].mean()),
            "h_err_median": float(np.median(eh[m])),
            "h_err_ci_lo": float(h_ci.get("ci_lo", np.nan)),
            "h_err_ci_hi": float(h_ci.get("ci_hi", np.nan)),
            "rel_w_pct": float((np.mean(rw[m]) - 1) * 100),
            "rel_h_pct": float((np.mean(rh[m]) - 1) * 100),
            "size_only_iou_mean": float(size_only_iou[m].mean()),
            "size_only_frac_lt05": float((size_only_iou[m] < 0.5).mean()),
            "size_only_corr_with_il": float(np.corrcoef(size_only_iou[m], il[m])[0, 1]),
            "lost_group_w_err_mean": float(ew[ml].mean()) if ml.any() else None,
            "lost_group_h_err_mean": float(eh[ml].mean()) if ml.any() else None,
            "kept_group_w_err_mean": float(ew[mk].mean()) if mk.any() else None,
            "kept_group_h_err_mean": float(eh[mk].mean()) if mk.any() else None,
        })

    overall = {
        "n_pre_covered": n_pre,
        "n_lost": int(lost.sum()),
        "lost_rate": float(lost[pre].mean()),
        "pre_cov05": float((ip[pre] >= 0.5).mean()),
        "l0_cov05": float((il[pre] >= 0.5).mean()),
        "d_cov05_pp": float((il[pre] >= 0.5).mean() - (ip[pre] >= 0.5).mean()) * 100,
        "pre_cov075": float((ip[pre] >= 0.75).mean()),
        "l0_cov075": float((il[pre] >= 0.75).mean()),
        "d_cov075_pp": float((il[pre] >= 0.75).mean() - (ip[pre] >= 0.75).mean()) * 100,
        "mean_iou_pre": float(ip[pre].mean()),
        "mean_iou_l0": float(il[pre].mean()),
        "mean_d_iou": float((il[pre] - ip[pre]).mean()),
        "w_err_mean": float(ew[pre].mean()),
        "h_err_mean": float(eh[pre].mean()),
        "rel_w_pct": float((np.mean(rw[pre]) - 1) * 100),
        "rel_h_pct": float((np.mean(rh[pre]) - 1) * 100),
        "size_only_iou_mean": float(size_only_iou[pre].mean()),
        "size_only_frac_lt05": float((size_only_iou[pre] < 0.5).mean()),
        "size_only_corr_with_il": float(np.corrcoef(size_only_iou[pre], il[pre])[0, 1]),
        "lost_group_w_err_mean": float(ew[lost].mean()),
        "lost_group_h_err_mean": float(eh[lost].mean()),
        "kept_group_w_err_mean": float(ew[kept].mean()),
        "kept_group_h_err_mean": float(eh[kept].mean()),
    }

    by_class = []
    for c in sorted(set(cls[pre])):
        m = pre & (cls == c)
        ml = lost & (cls == c)
        by_class.append({
            "class": str(c),
            "n": int(m.sum()),
            "n_lost": int(ml.sum()),
            "frac_lt16px": float((short[m] < 16).mean()),
            "lost_rate": float(lost[m].mean()),
            "w_err_mean": float(ew[m].mean()),
            "h_err_mean": float(eh[m].mean()),
        })
    by_class.sort(key=lambda d: -d["lost_rate"])

    # V5 per-size-bin deltas (accepted V5 numbers; read from v5_groups.json)
    v5g = json.loads((OUT_DIR / "v5_groups.json").read_text(encoding="utf-8"))
    v5_by_size = {}
    for name, blk in v5g["interventions"].items():
        rows = {}
        for lab in labels:
            r = blk["per_group"]["size_short_px"].get(lab)
            if r is None:
                continue
            rows[lab] = {
                "n": r["n"], "n_lost": r["n_lost"],
                "d_cov05_pp": r["d_cov05_pp"],
                "d_cov075_lost_vs_fallback_pp": r["d_cov075_lost_pp"],
            }
        v5_by_size[name] = rows

    # ------------------------------------------------------------------ figures
    # 1) chain diagram
    fig, ax = plt.subplots(figsize=(12.5, 4.6))
    ax.set_xlim(0, 12.5)
    ax.set_ylim(0, 4.6)
    ax.axis("off")
    boxes = [
        (0.2, 2.4, 2.0, 1.5, "GT boxes (val, non-difficult)\n64,514 GT"), 
        (2.55, 2.4, 2.45, 1.5, "Encoder-selected queries\nq(g)=argmax quad-IoU; ie>=0.5\n56,181 rows"),
        (5.35, 2.4, 2.55, 1.5, "pre-covered set\nip>=0.5 with GT\n49,768 rows\n(pre box >=0.5 BY DEFINITION)"),
        (8.25, 2.4, 2.25, 1.5, "L0 output (head0 refine)\nkept 34,743 (69.81%)\nlost 15,025 (30.19%)"),
    ]
    for x, y, w, h, txt in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06",
                                    fc="#f2f4f7", ec="#5f6368", lw=1.2))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=9)
    for x0, x1 in ((2.22, 2.55), (5.02, 5.35), (7.92, 8.25)):
        ax.add_patch(FancyArrowPatch((x0, 3.15), (x1, 3.15), arrowstyle="-|>",
                                     mutation_scale=16, lw=1.4, color="#5f6368"))
    ax.text(6.25, 1.55, "the loss measured below happens HERE:\nthe encoder picked the right query and the pre box already "
                        "passes 0.5,\nthen the L0 refinement pushes 30.19% of them below 0.5",
            ha="center", va="center", fontsize=10, color="#b00020")
    ax.text(10.1, 1.0, "small objects are the main victims:\n<16px: 47.10% lost   |   16-32px: 26.65%   |   >=32px: 0.31-0.82%",
            ha="center", va="center", fontsize=9.5)
    ax.set_title("L0 degradation chain (val, single collection realization)", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "so_chain.png", dpi=150)
    plt.close(fig)

    # 2) lost rate / coverage / IoU by size
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))
    xs = np.arange(len(by_bin))
    labs = [b["bin"] for b in by_bin]
    axes[0].bar(xs, [b["n_lost"] for b in by_bin], color=C_LOST, label="lost")
    axes[0].bar(xs, [b["n"] - b["n_lost"] for b in by_bin], bottom=[b["n_lost"] for b in by_bin],
                color=C_KEEP, label="kept")
    for x, b in zip(xs, by_bin):
        axes[0].text(x, b["n"] * 0.5, f"{b['n']}\n({b['n_lost']} lost)", ha="center",
                     va="center", fontsize=7.5, color="white")
    axes[0].set_xticks(xs, labs, fontsize=8)
    axes[0].set_ylabel("pre-covered rows")
    axes[0].set_title("rows by GT short side")
    axes[0].legend(fontsize=8)

    axes[1].bar(xs, [b["lost_rate"] * 100 for b in by_bin], color=C_LOST)
    for x, b in zip(xs, by_bin):
        axes[1].text(x, b["lost_rate"] * 100 + 1.2, f"{b['lost_rate']*100:.2f}%",
                     ha="center", fontsize=8)
    axes[1].axhline(30.19, color="k", ls="--", lw=1, label="overall 30.19%")
    axes[1].set_ylim(0, 55)
    axes[1].set_xticks(xs, labs, fontsize=8)
    axes[1].set_ylabel("lost rate (%)")
    axes[1].set_title("L0 lost rate (pre -> L0 < 0.5)")
    axes[1].legend(fontsize=8)

    x2 = np.arange(len(by_bin))
    axes[2].bar(x2 - 0.2, [b["mean_iou_pre"] for b in by_bin], 0.4, color=C_PRE, label="pre box mean IoU")
    axes[2].bar(x2 + 0.2, [b["mean_iou_l0"] for b in by_bin], 0.4, color=C_L0, label="L0 box mean IoU")
    for x, b in zip(x2, by_bin):
        axes[2].text(x, min(b["mean_iou_pre"], b["mean_iou_l0"]) - 0.06,
                     f"{b['mean_d_iou']:+.3f}", ha="center", fontsize=7.5)
    axes[2].set_xticks(x2, labs, fontsize=8)
    axes[2].set_ylim(0.3, 1.0)
    axes[2].set_ylabel("mean IoU with GT")
    axes[2].set_title("IoU before vs after L0")
    axes[2].legend(fontsize=8)
    fig.suptitle("Where the degradation happens: L0 damage is concentrated in small objects", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "so_lost_by_size.png", dpi=150)
    plt.close(fig)

    # 3) IoU ECDF by size group
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    groups_spec = [("<16 px", pre & (short < 16)), ("16-32 px", pre & (short >= 16) & (short < 32)),
                   (">=32 px", pre & (short >= 32))]
    for ax, (gname, m) in zip(axes, groups_spec):
        for arr, lab, color in ((ip, "pre box", C_PRE), (il, "L0 box", C_L0)):
            xs, ys = ecdf(arr[m])
            ax.plot(xs, ys, lw=1.8, color=color, label=lab)
        ax.axvline(0.5, color=C_LOST, ls="--", lw=1.0, label="0.5 threshold")
        ax.axvline(0.75, color="gray", ls=":", lw=1.0)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("IoU with GT")
        ax.set_ylabel("ECDF")
        ax.set_title(f"{gname} (n={int(m.sum())})\nlost rate {lost[m].mean()*100:.2f}%")
        ax.legend(fontsize=7.5)
        ax.grid(alpha=0.3)
    fig.suptitle("IoU distribution before/after L0: the <16px shift crosses the 0.5 threshold", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "so_iou_ecdf.png", dpi=150)
    plt.close(fig)

    # 4) mode-error decomposition
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))
    xs = np.arange(len(by_bin))
    axes[0].bar(xs - 0.2, [b["w_err_mean"] for b in by_bin], 0.4, color="#1f77b4", label="w_err")
    axes[0].bar(xs + 0.2, [b["h_err_mean"] for b in by_bin], 0.4, color="#d62728", label="h_err")
    for x, b in zip(xs, by_bin):
        axes[0].text(x - 0.2, b["w_err_mean"] + 0.08, f"{b['w_err_mean']:+.2f}", ha="center", fontsize=7.5)
        axes[0].text(x + 0.2, b["h_err_mean"] - 0.16, f"{b['h_err_mean']:+.2f}", ha="center", fontsize=7.5)
    axes[0].axhline(0, color="k", lw=0.8)
    axes[0].set_xticks(xs, labs, fontsize=8)
    axes[0].set_ylabel("mean mode error (distance units)")
    axes[0].set_title("V1: mode error by size (w up, h down)")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3, axis="y")

    axes[1].bar(xs - 0.2, [b["rel_w_pct"] for b in by_bin], 0.4, color="#1f77b4", label="width")
    axes[1].bar(xs + 0.2, [b["rel_h_pct"] for b in by_bin], 0.4, color="#d62728", label="height")
    for x, b in zip(xs, by_bin):
        axes[1].text(x - 0.2, b["rel_w_pct"] + 1.5, f"{b['rel_w_pct']:+.0f}%", ha="center", fontsize=7.5)
        axes[1].text(x + 0.2, b["rel_h_pct"] - 4, f"{b['rel_h_pct']:+.0f}%", ha="center", fontsize=7.5)
    axes[1].axhline(0, color="k", lw=0.8)
    axes[1].set_xticks(xs, labs, fontsize=8)
    axes[1].set_ylabel("predicted / GT size change (%)")
    axes[1].set_title("implied size change (wider, shorter)")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3, axis="y")

    axes[2].bar(xs - 0.2, [b["size_only_frac_lt05"] * 100 for b in by_bin], 0.4,
                color="#7f7f7f", label="size-only IoU < 0.5 (%)")
    axes[2].bar(xs + 0.2, [b["lost_rate"] * 100 for b in by_bin], 0.4, color=C_LOST, label="actual lost (%)")
    axes[2].set_xticks(xs, labs, fontsize=8)
    axes[2].set_ylabel("percent of rows")
    axes[2].set_title("size errors alone predict the lost rate\n(overall: 29.8% vs 30.19%; corr 0.966)")
    axes[2].legend(fontsize=8)
    axes[2].grid(alpha=0.3, axis="y")
    fig.suptitle("Why small objects: the width/height mode error is large relative to their size", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "so_mode_decomposition.png", dpi=150)
    plt.close(fig)

    # 5) per-class lost rate (classes with n>=100; container-crane n=2 excluded)
    cs = [c for c in by_class if c["n"] >= 100]
    ys = np.arange(len(cs))
    frac = np.array([c["frac_lt16px"] for c in cs])
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    cmap = plt.cm.viridis
    colors = cmap(frac)
    ax.barh(ys, [c["lost_rate"] * 100 for c in cs], color=colors, edgecolor="k", lw=0.3)
    for y, c in zip(ys, cs):
        ax.text(c["lost_rate"] * 100 + 0.7, y, f"{c['lost_rate']*100:.1f}%  (n={c['n']})",
                va="center", fontsize=7.5)
    ax.set_yticks(ys, [c["class"] for c in cs], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 66)
    ax.set_xlabel("L0 lost rate (%)")
    ax.set_title("L0 lost rate by class (val pre-covered; n>=100)\n"
                 "color = fraction of the class rows with GT short side <16px")
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 0.7))
    cb = fig.colorbar(sm, ax=ax)
    cb.set_label("fraction of rows with GT short side <16px")
    ax.grid(alpha=0.3, axis="x")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "so_class.png", dpi=150)
    plt.close(fig)

    # 6) V5 interventions by size bin
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.6))
    names = list(v5_by_size.keys())
    w = 0.26
    xs = np.arange(len(labs))
    for j, name in enumerate(names):
        rows = v5_by_size[name]
        vals = [rows.get(lab, {}).get("d_cov05_pp", np.nan) for lab in labs]
        axes[0].bar(xs + (j - 1) * w, vals, w, label=LABELS[name], color=COLORS[name])
    axes[0].axhline(0, color="k", lw=0.8)
    axes[0].set_xticks(xs, labs, fontsize=8)
    axes[0].set_ylabel("delta coverage@0.5 vs L0 (pp)")
    axes[0].set_title("intervention gain by size (best <16px: +3.24pp vs 47.10pp gap)")
    axes[0].legend(fontsize=7.5)
    axes[0].grid(alpha=0.3, axis="y")

    for j, name in enumerate(names):
        rows = v5_by_size[name]
        vals = [rows.get(lab, {}).get("d_cov075_lost_vs_fallback_pp", np.nan) for lab in labs]
        axes[1].bar(xs + (j - 1) * w, vals, w, label=LABELS[name], color=COLORS[name])
    axes[1].axhline(0, color="k", lw=0.8)
    axes[1].set_xticks(xs, labs, fontsize=8)
    axes[1].set_ylabel("delta coverage@0.75 on lost vs fallback (pp)")
    axes[1].set_title("still far below the pre fallback on small objects (-59..-70pp)")
    axes[1].legend(fontsize=7.5)
    axes[1].grid(alpha=0.3, axis="y")
    fig.suptitle("V5: the three head-input interventions do not rescue the small-object loss", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "so_v5_by_size.png", dpi=150)
    plt.close(fig)

    # ------------------------------------------------------------------ JSON
    summary = {
        "meta": {
            "script": "tools/analysis/dota_study/l0_vis/small_object_link_report.py",
            "purpose": "translate the accepted L0 diagnostics into a small-object degradation narrative",
            "basis": "unified val NPZ (single realization, 56,181 rows) + v1_metrics.json + v5_groups.json",
            "no_new_inference": True,
            "no_training": True,
            "coverage_not_ap": "all numbers are localization coverage/IoU semantics; NOT AP and not a deployment claim",
            "scope": "only the L0 refinement stage for queries already selected by the encoder (ie>=0.5); "
                     "encoder misses/classification/ranking/NMS are outside this diagnostic",
            "size_only_iou_definition": "per-row IoU of the predicted w,h vs GT w,h (same center/angle ignored): "
                                        "(1+pred_mode_w/4)/(1+target_mode_w/4) and same for h, then min/max product",
            "decomposition_role": "descriptive decomposition of the measured IoU loss; no head/attention attribution",
        },
        "overall": overall,
        "by_size_bin": by_bin,
        "by_class": by_class,
        "v5_by_size_bin": v5_by_size,
        "v1_v5_meaning": [
            {"exp": "V1", "finding": "mode error has a stable size structure; w up / h down, small objects worst",
             "link": "explains why the <16px rows lose 47.10% while >=32px lose 0.31-0.82%"},
            {"exp": "V2", "finding": "linear probe on head_in improves only 0.9%/3.0% (below the 20% gate)",
             "link": "the needed size correction is not linearly readable from head_input at this capacity"},
            {"exp": "V3", "finding": "small average signed response along preset directions; large per-row range",
             "link": "a small fixed shift along those directions does not correct the small-object error"},
            {"exp": "V4", "finding": "pooled attention metrics are normal/weakly correlated; per-head differences exist but observational",
             "link": "no simple attention-level switch explains or fixes the loss"},
            {"exp": "V5", "finding": "three head-input interventions all fail admission (best <16px gain +3.24pp vs 47.10pp gap)",
             "link": "simple head_input fixes are insufficient; no training admission"},
        ],
        "figures": ["so_chain.png", "so_lost_by_size.png", "so_iou_ecdf.png",
                    "so_mode_decomposition.png", "so_class.png", "so_v5_by_size.png"],
        "caveats": [
            "coverage != AP; AP attribution requires separate evaluation after any training/structure change",
            "single val realization; batch composition affects per-row L0 outputs",
            "the size-only decomposition is descriptive and ignores center/angle errors (their contribution is second-order: corr 0.966)",
            "the diagnostic covers only the L0 body for encoder-selected queries; it says nothing about encoder recall/classification",
        ],
    }
    (OUT_DIR / "small_object_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    print("wrote", OUT_DIR / "small_object_summary.json")
    print(f"overall: lost {overall['lost_rate']*100:.2f}% | <16px lost "
          f"{by_bin[0]['lost_rate']*100:.2f}% | >=32px "
          f"{min(b['lost_rate'] for b in by_bin[2:])*100:.2f}-{max(b['lost_rate'] for b in by_bin[2:])*100:.2f}%")
    print("figures:", ", ".join(summary["figures"]))


if __name__ == "__main__":
    main()
