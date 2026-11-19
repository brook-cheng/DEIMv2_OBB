"""V4: observational study of L0 cross-attn reference and sampling geometry
(plan v1.3 section 5). No stage attribution (R03), no intervention.

Per row (val, ie>=0.5):
  ref center distance (normalized by GT short side), ref center inside GT,
  sampling-location inside-GT ratio, attention mass inside GT, attention entropy
  (pooled / per head / per level).

Outputs: v4_metrics.json, v4_inside_metrics.png, v4_ref_distance.png,
v4_mass_vs_iou.png
"""
from __future__ import annotations

import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common import (  # noqa: E402
    load_frozen_config, load_val_unified, make_sets, match_gt, mode_targets,
    modes_from_4_np, spearman, save_json, OUT_DIR,
)


def main():
    cfg = load_frozen_config()
    v4c = cfg["v4"]
    z = load_val_unified()
    sets = make_sets(z)
    pre_mask = sets["pre"]

    meta_p = OUT_DIR / "l0_vis_val_full.npz.meta.json"
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    H = meta["attn_geometry"]["n_heads"]
    P_LIST = meta["attn_geometry"]["num_points_list"]
    P = sum(P_LIST)
    cum = np.cumsum(P_LIST)
    level_slices = [slice(0, cum[0])] + [slice(int(cum[i - 1]), int(cum[i]))
                                        for i in range(1, len(P_LIST))]

    N = len(z["patch"])
    ref = z["attn_ref"]                       # [N,4]
    s_loc = z["s_loc"].reshape(N, H, P, 2)    # [N,H,P,2]
    s_w = z["s_w"].reshape(N, H, P)           # [N,H,P]
    gtc = z["gt_corners"].reshape(N, 4, 2)
    short = z["short"]

    # ---- reference geometry ----
    ref_c = ref[:, :2] * 1024.0
    gt_c = gtc.mean(axis=1)
    ref_dist_norm = np.linalg.norm(ref_c - gt_c, axis=1) / np.maximum(short, 1.0)

    from common import point_in_quad
    ref_inside = np.array([point_in_quad(ref_c[i], gtc[i]) for i in range(N)])

    # ---- sampling geometry (points inside GT quad) ----
    from common import points_in_quad
    inside = np.zeros((N, H, P), dtype=bool)
    loc_px = s_loc * 1024.0
    for i in range(N):
        inside[i] = points_in_quad(loc_px[i].reshape(-1, 2), gtc[i]).reshape(H, P)

    pooled_inside_ratio = inside.mean(axis=(1, 2))
    mass = s_w
    pooled_mass_inside = (mass * inside).sum(axis=(1, 2)) / mass.sum(axis=(1, 2)).clip(1e-9)

    # entropy (pooled over all H*P per row; and per head)
    eps = 1e-12
    ent_pooled = -np.sum(s_w * np.log(s_w + eps), axis=(1, 2))
    ent_per_head = -np.sum(s_w * np.log(s_w + eps), axis=2)  # [N,H]

    # per-level pooled metrics (level-major point order)
    level_ratio, level_mass = [], []
    for sl in level_slices:
        level_ratio.append(float(inside[:, :, sl].mean()))
        level_mass.append(float((mass[:, :, sl] * inside[:, :, sl]).sum()
                                / mass[:, :, sl].sum().clip(1e-9)))

    # ---- group stats ----
    def group_stats(mask, name):
        m = pre_mask & mask
        n = int(m.sum())
        out = {"n": n}
        if n < v4c["min_group_n"]:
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

    # ---- correlations (descriptive) ----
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

    # per-head, per-group medians (recomputed from inside/mass per group)
    def per_head_group(m):
        idx = np.where(m)[0]
        if len(idx) < v4c["min_group_n"]:
            return None, None
        r = inside[idx].mean(axis=0)                                   # [H,P]
        mm = (mass[idx] * inside[idx]).sum(0) / mass[idx].sum(0).clip(1e-9)
        return r.mean(axis=1), mm.mean(axis=1)                        # [H], [H]

    head_group = {}
    for gname, gm in (("all", pre_mask), ("lost", sets["lost"]), ("kept", sets["kept"])):
        r, mm = per_head_group(gm)
        if r is not None:
            head_group[gname] = {"ratio_per_head": r.tolist(), "mass_per_head": mm.tolist()}

    results = {
        "n_rows": N,
        "n_pre_covered": int(pre_mask.sum()),
        "attn_geometry": meta["attn_geometry"],
        "groups": {"all_pre_covered": g_all, "lost": g_lost, "kept": g_kept},
        "per_level": {
            "sample_inside_ratio": level_ratio,
            "attn_mass_inside": level_mass,
            "num_points_list": P_LIST,
        },
        "correlations": corr,
        "head_group": head_group,
        "note": "observational only (R03); attention reference is the 4D box before L0, separate from pre/FDR anchor (after)",
    }
    save_json(results, "v4_metrics.json")
    print("V4 groups:", json.dumps({k: v for k, v in results["groups"].items()}, indent=1))
    print("per-level ratio:", [round(x, 4) for x in level_ratio])
    print("per-level mass:", [round(x, 4) for x in level_mass])

    # ---------------- figures ----------------
    # 1) inside metrics: lost vs kept (pooled + per level)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    labs = ["all"] + [f"L{i+1}(p={P_LIST[i]})" for i in range(len(P_LIST))]
    ratio_all = [g_all["sample_inside_ratio_median"]] + [
        float(np.median(pooled_inside_ratio[pre_mask]))]  # placeholder
    # per-level medians per group
    def level_medians(mask):
        idx = np.where(mask)[0]
        out = [float(np.median(pooled_inside_ratio[idx]))]
        for sl in level_slices:
            out.append(float(np.median(inside[idx][:, :, sl].mean(axis=1))))
        return out
    rm_all, rm_lost, rm_kept = (level_medians(pre_mask), level_medians(sets["lost"]),
                                level_medians(sets["kept"]))
    mm_all, mm_lost, mm_kept = (
        [float(np.median(pooled_mass_inside[pre_mask]))] +
        [float(np.median((mass[pre_mask][:, :, sl] * inside[pre_mask][:, :, sl]).mean(axis=1)
                         / (mass[pre_mask][:, :, sl]).mean(axis=1))) for sl in level_slices],
        [float(np.median(pooled_mass_inside[sets["lost"]]))] +
        [float(np.median((mass[sets["lost"]][:, :, sl] * inside[sets["lost"]][:, :, sl]).mean(axis=1)
                         / (mass[sets["lost"]][:, :, sl]).mean(axis=1))) for sl in level_slices],
        [float(np.median(pooled_mass_inside[sets["kept"]]))] +
        [float(np.median((mass[sets["kept"]][:, :, sl] * inside[sets["kept"]][:, :, sl]).mean(axis=1)
                         / (mass[sets["kept"]][:, :, sl]).mean(axis=1))) for sl in level_slices],
    )
    x = np.arange(len(labs))
    w = 0.26
    for vals, lab, color in ((rm_all, "all pre-covered", "gray"),
                             (rm_lost, "lost", "tab:red"),
                             (rm_kept, "kept", "tab:green")):
        axes[0].bar(x + (lab == "lost" and w or (lab == "kept" and -w or 0)) * 0.9, vals,
                    width=w * 0.9, label=lab, color=color, alpha=0.8)
    axes[0].set_xticks(x, labs)
    axes[0].set_ylabel("median inside-GT ratio")
    axes[0].set_title("V4  sampling locations inside GT")
    axes[0].legend()
    axes[0].grid(alpha=0.3, axis="y")
    for vals, lab in ((mm_all, "all"), (mm_lost, "lost"), (mm_kept, "kept")):
        axes[1].bar(x + (lab == "lost" and w or (lab == "kept" and -w or 0)) * 0.9, vals,
                    width=w * 0.9, label=lab,
                    color="gray" if lab == "all" else ("tab:red" if lab == "lost" else "tab:green"),
                    alpha=0.8)
    axes[1].set_xticks(x, labs)
    axes[1].set_ylabel("median attention mass inside GT")
    axes[1].set_title("V4  attention mass inside GT")
    axes[1].legend()
    axes[1].grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "v4_inside_metrics.png", dpi=150)
    plt.close(fig)

    # 2) ref center distance distribution
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for gname, gm, color in (("lost", sets["lost"], "tab:red"),
                             ("kept", sets["kept"], "tab:green")):
        ax.hist(ref_dist_norm[pre_mask & gm], bins=50, alpha=0.55, label=gname, color=color)
    ax.axvline(ref_dist_norm[pre_mask].mean(), color="k", ls="--", lw=0.8)
    ax.set_xlabel("ref center to GT center distance / GT short side")
    ax.set_title("V4  attention reference center offset (lost vs kept)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "v4_ref_distance.png", dpi=150)
    plt.close(fig)

    # 3) attention mass inside vs L0 IoU
    fig, ax = plt.subplots(figsize=(7, 5))
    m = pre_mask
    ax.scatter(pooled_mass_inside[m], iou[m], s=3, alpha=0.25, c="tab:blue")
    ax.set_xlabel("attention mass inside GT")
    ax.set_ylabel("L0 IoU with GT")
    r = corr["mass_inside_vs_iou"]
    ax.set_title(f"V4  attention mass inside GT vs L0 IoU (Spearman ρ={r:.3f})")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "v4_mass_vs_iou.png", dpi=150)
    plt.close(fig)

    print("V4 done")


if __name__ == "__main__":
    main()
