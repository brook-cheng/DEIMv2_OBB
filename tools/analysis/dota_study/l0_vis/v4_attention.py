"""V4: observational study of L0 cross-attn reference and sampling geometry
(plan v1.3 section 5; corrected per review 20261120_0929).

No stage attribution (R03), no intervention.

Per row (val, pre-covered by default):
  ref center distance (normalized by GT short side), ref center inside GT,
  sampling-location inside-GT ratio, attention mass inside GT, attention entropy
  (pooled / per head / per level).

Review corrections:
  * per-level metrics are computed on the PRE-COVERED rows only (the old code used
    all C_enc rows while the report table used pre-covered);
  * per-head attention mass inside is reported with TWO explicit definitions:
    - ``pooled``: sum over rows and points of w*inside / sum of w (mass weighted);
    - ``rowmean``: per-row ratio then mean over rows.
    Pooled aggregation can cancel head-level differences; both are reported, with
    lost/kept differences in percentage points and an aggregation note.
  * the observation stays descriptive: no "normal" reference and no stage
    attribution.

Outputs: v4_metrics.json, v4_inside_metrics.png, v4_ref_distance.png,
         v4_mass_vs_iou.png, v4_per_head.png
"""
from __future__ import annotations

import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common import (  # noqa: E402
    load_val_unified, make_sets, match_gt, mode_targets, modes_from_4_np,
    spearman, save_json, OUT_DIR, point_in_quad, points_in_quad,
)


def main():
    z = load_val_unified()
    sets = make_sets(z)
    pre_mask = sets["pre"]
    n_pre = int(pre_mask.sum())

    meta_p = OUT_DIR / "l0_vis_val_full.npz.meta.json"
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    H = meta["attn_geometry"]["n_heads"]
    P_LIST = meta["attn_geometry"]["num_points_list"]
    P = sum(P_LIST)
    cum = np.cumsum(P_LIST)
    level_slices = [slice(0, cum[0])] + [slice(int(cum[i - 1]), int(cum[i]))
                                        for i in range(1, len(P_LIST))]

    N = len(z["patch"])
    ref = z["attn_ref"]                       # [N,4] initial 4D reference
    s_loc = z["s_loc"].reshape(N, H, P, 2)    # normalized sampling locations
    s_w = z["s_w"].reshape(N, H, P)           # per-head softmax weights
    gtc = z["gt_corners"].reshape(N, 4, 2)    # pixel-space ORIGINAL GT quads
    short = z["short"]

    # ---- reference geometry (all rows for the ref_inside check, pre for stats) ----
    ref_c = ref[:, :2] * 1024.0
    gt_c = gtc.mean(axis=1)
    ref_dist_norm = np.linalg.norm(ref_c - gt_c, axis=1) / np.maximum(short, 1.0)
    ref_inside = np.array([point_in_quad(ref_c[i], gtc[i]) for i in range(N)])

    # ---- sampling geometry (points inside GT quad) ----
    inside = np.zeros((N, H, P), dtype=bool)
    loc_px = s_loc * 1024.0
    for i in range(N):
        inside[i] = points_in_quad(loc_px[i].reshape(-1, 2), gtc[i]).reshape(H, P)

    pooled_inside_ratio = inside.mean(axis=(1, 2))
    mass = s_w.astype(np.float64)
    pooled_mass_inside = (mass * inside).sum(axis=(1, 2)) / mass.sum(axis=(1, 2)).clip(1e-9)

    # entropy (pooled over all H*P per row; and per head)
    eps = 1e-12
    ent_pooled = -np.sum(s_w * np.log(s_w + eps), axis=(1, 2))
    ent_per_head = -np.sum(s_w * np.log(s_w + eps), axis=2)  # [N,H]

    # ---- per-level metrics on pre-covered rows only ----
    level_ratio, level_mass = [], []
    for sl in level_slices:
        level_ratio.append(float(inside[pre_mask][:, :, sl].mean()))
        level_mass.append(float((mass[pre_mask][:, :, sl] * inside[pre_mask][:, :, sl]).sum()
                                / mass[pre_mask][:, :, sl].sum().clip(1e-9)))

    # ---- group stats (pre-covered rows) ----
    def group_stats(mask, name):
        m = pre_mask & mask
        n = int(m.sum())
        out = {"n": n}
        if n < 20:
            return out
        out.update({
            "ref_inside_rate": float(ref_inside[m].mean()),
            "ref_dist_norm_median": float(np.median(ref_dist_norm[m])),
            "sample_inside_ratio_median": float(np.median(pooled_inside_ratio[m])),
            "attn_mass_inside_median": float(np.median(pooled_mass_inside[m])),
            "entropy_median": float(np.median(ent_pooled[m])),
        })
        return out

    g_all = group_stats(np.ones(N, bool), "all")
    g_lost = group_stats(sets["lost"], "lost")
    g_kept = group_stats(sets["kept"], "kept")

    # ---- correlations (descriptive, pre-covered rows) ----
    dist4 = z["distance"][:, :4]
    pw, ph = modes_from_4_np(dist4)
    gt_m, _ = match_gt(z["pre_box"], z["gt_box"])
    tw, th = mode_targets(z["pre_box"], gt_m)
    ew, eh = pw - tw, ph - th
    iou = z["il"]
    corr = {
        "mass_inside_vs_iou": spearman(pooled_mass_inside[pre_mask], iou[pre_mask]),
        "inside_ratio_vs_iou": spearman(pooled_inside_ratio[pre_mask], iou[pre_mask]),
        "mass_inside_vs_werr_abs": spearman(pooled_mass_inside[pre_mask], np.abs(ew[pre_mask])),
        "inside_ratio_vs_werr_abs": spearman(pooled_inside_ratio[pre_mask], np.abs(ew[pre_mask])),
        "mass_inside_vs_herr_abs": spearman(pooled_mass_inside[pre_mask], np.abs(eh[pre_mask])),
        "ref_dist_norm_vs_werr_abs": spearman(ref_dist_norm[pre_mask], np.abs(ew[pre_mask])),
    }

    # ---- per-head metrics, two mass definitions (review 20261120_0929 §3) ----
    def head_metrics(mask):
        m = pre_mask & mask
        idx = np.where(m)[0]
        n = len(idx)
        if n < 20:
            return None
        w = mass[idx]                                    # [n,H,P]
        ins = inside[idx]
        pooled = (w * ins).sum(axis=(0, 2)) / w.sum(axis=(0, 2)).clip(1e-12)   # [H]
        per_row = (w * ins).sum(axis=2) / w.sum(axis=2).clip(1e-12)            # [n,H]
        rowmean = per_row.mean(axis=0)                                         # [H]
        ratio = ins.mean(axis=(0, 2))                                          # [H]
        return {
            "n": int(n),
            "pooled_mass_inside": pooled.tolist(),
            "rowmean_mass_inside": rowmean.tolist(),
            "inside_ratio": ratio.tolist(),
        }

    hm_all = head_metrics(np.ones(N, bool))
    hm_lost = head_metrics(sets["lost"])
    hm_kept = head_metrics(sets["kept"])
    per_head = {
        "note": ("per-head metrics on pre-covered rows; pooled = mass-weighted over rows, "
                 "rowmean = mean of per-row ratios; lost/kept deltas in pp"),
        "all": hm_all, "lost": hm_lost, "kept": hm_kept,
        "delta_lost_minus_kept_pp": {
            "inside_ratio": [float((a - b) * 100) for a, b in
                             zip(hm_lost["inside_ratio"], hm_kept["inside_ratio"])],
            "pooled_mass_inside": [float((a - b) * 100) for a, b in
                                   zip(hm_lost["pooled_mass_inside"], hm_kept["pooled_mass_inside"])],
            "rowmean_mass_inside": [float((a - b) * 100) for a, b in
                                    zip(hm_lost["rowmean_mass_inside"], hm_kept["rowmean_mass_inside"])],
        },
    }

    results = {
        "n_rows": N,
        "n_pre_covered": n_pre,
        "row_set": "pre-covered for all group/per-head/per-level metrics",
        "attn_geometry": meta["attn_geometry"],
        "groups": {"all_pre_covered": g_all, "lost": g_lost, "kept": g_kept},
        "per_level": {
            "mask": "pre_covered",
            "sample_inside_ratio": level_ratio,
            "attn_mass_inside": level_mass,
            "num_points_list": P_LIST,
        },
        "head_metrics": {
            "inside_ratio": hm_all["inside_ratio"],
            "pooled_mass_inside": hm_all["pooled_mass_inside"],
            "rowmean_mass_inside": hm_all["rowmean_mass_inside"],
            "lost": hm_lost, "kept": hm_kept,
            "delta_lost_minus_kept_pp": per_head["delta_lost_minus_kept_pp"],
        },
        "per_head_detail": per_head,
        "correlations": corr,
        "aggregation_note": (
            "pooled correlations are descriptive; per-head lost-vs-kept differences exist "
            "and can cancel in pooled aggregates; no 'normal' reference is defined and no "
            "stage attribution is made (R03, review 20261120_0929 I08)."),
        "note": "observational only (R03); attention reference is the 4D box before L0, "
                "separate from pre/FDR anchor (after)",
    }
    save_json(results, "v4_metrics.json")
    print("V4 groups:", json.dumps(results["groups"], indent=1))
    print("per-level ratio (pre-covered):", [round(x, 4) for x in level_ratio])
    print("per-level mass  (pre-covered):", [round(x, 4) for x in level_mass])
    print("per-head inside ratio lost-kept pp:",
          [round(x, 2) for x in per_head["delta_lost_minus_kept_pp"]["inside_ratio"]])

    # ---------------- figures ----------------
    labs = ["all \n(pre-covered)"] + [f"L{i+1}(p={P_LIST[i]})" for i in range(len(P_LIST))]

    def level_medians(mask):
        idx = np.where(mask)[0]
        out = [float(np.median(pooled_inside_ratio[idx]))]
        for sl in level_slices:
            out.append(float(np.median(inside[idx][:, :, sl].mean(axis=1))))
        return out

    def level_mass_medians(mask):
        idx = np.where(mask)[0]
        out = [float(np.median(pooled_mass_inside[idx]))]
        for sl in level_slices:
            r = (mass[idx][:, :, sl] * inside[idx][:, :, sl]).sum(axis=(1, 2)) \
                / mass[idx][:, :, sl].sum(axis=(1, 2)).clip(1e-12)
            out.append(float(np.median(r)))
        return out

    rm_all = level_medians(pre_mask)
    rm_lost = level_medians(sets["lost"])
    rm_kept = level_medians(sets["kept"])
    mm_all = level_mass_medians(pre_mask)
    mm_lost = level_mass_medians(sets["lost"])
    mm_kept = level_mass_medians(sets["kept"])

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    x = np.arange(len(labs))
    w = 0.26
    for off, vals, lab, color in ((-w, rm_all, "all pre-covered", "gray"),
                                  (0.0, rm_lost, "lost", "tab:red"),
                                  (w, rm_kept, "kept", "tab:green")):
        axes[0].bar(x + off, vals, width=w * 0.92, label=lab, color=color, alpha=0.85)
    axes[0].set_xticks(x, labs, fontsize=8)
    axes[0].set_ylabel("median inside-GT ratio (pre-covered)")
    axes[0].set_title("V4  sampling locations inside GT")
    axes[0].legend()
    axes[0].grid(alpha=0.3, axis="y")
    for off, vals, lab, color in ((-w, mm_all, "all pre-covered", "gray"),
                                  (0.0, mm_lost, "lost", "tab:red"),
                                  (w, mm_kept, "kept", "tab:green")):
        axes[1].bar(x + off, vals, width=w * 0.92, label=lab, color=color, alpha=0.85)
    axes[1].set_xticks(x, labs, fontsize=8)
    axes[1].set_ylabel("median attention mass inside GT (pre-covered)")
    axes[1].set_title("V4  attention mass inside GT")
    axes[1].legend()
    axes[1].grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "v4_inside_metrics.png", dpi=150)
    plt.close(fig)

    # 2) ref center distance distribution (pre-covered)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for gname, gm, color in (("lost", sets["lost"], "tab:red"),
                             ("kept", sets["kept"], "tab:green")):
        ax.hist(ref_dist_norm[pre_mask & gm], bins=50, alpha=0.55, label=gname, color=color)
    ax.axvline(ref_dist_norm[pre_mask].mean(), color="k", ls="--", lw=0.8)
    ax.set_xlabel("ref center to GT center distance / GT short side")
    ax.set_title("V4  attention reference center offset (lost vs kept, pre-covered)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "v4_ref_distance.png", dpi=150)
    plt.close(fig)

    # 3) attention mass inside vs L0 IoU (pre-covered)
    fig, ax = plt.subplots(figsize=(7, 5))
    m = pre_mask
    ax.scatter(pooled_mass_inside[m], iou[m], s=3, alpha=0.25, c="tab:blue")
    ax.set_xlabel("attention mass inside GT")
    ax.set_ylabel("L0 IoU with GT")
    r = corr["mass_inside_vs_iou"]
    ax.set_title(f"V4  attention mass inside GT vs L0 IoU (Spearman rho={r:.3f})")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "v4_mass_vs_iou.png", dpi=150)
    plt.close(fig)

    # 4) per-head inside / mass, lost vs kept (review §3)
    heads = np.arange(H)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for ax, key, title in (
            (axes[0], "inside_ratio", "inside-GT ratio"),
            (axes[1], "pooled_mass_inside", "attention mass inside (pooled)"),
            (axes[2], "rowmean_mass_inside", "attention mass inside (row mean)")):
        ax.bar(heads - 0.2, np.asarray(hm_lost[key]) * 100, 0.4, label="lost", color="tab:red")
        ax.bar(heads + 0.2, np.asarray(hm_kept[key]) * 100, 0.4, label="kept", color="tab:green")
        ax.set_xticks(heads)
        ax.set_xlabel("head index (0-based)")
        ax.set_ylabel(f"{title} (%)")
        ax.set_title(f"V4  per-head {title}\npre-covered rows")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "v4_per_head.png", dpi=150)
    plt.close(fig)

    print("V4 done")


if __name__ == "__main__":
    main()
