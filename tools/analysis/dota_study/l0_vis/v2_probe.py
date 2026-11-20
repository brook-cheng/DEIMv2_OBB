"""V2: linear probe on head_in -> diagnostic mode target (plan v1.3 section 3;
corrected per review 20261120_0929 I04 / section 3).

- Feature: head_in (256), standardized with TRAIN mean/std for the final probe.
- Target: mode_w*, mode_h* = S*(GT_matched/pre - 1), per dimension, pre-covered rows.
- Fit: Ridge on train, alpha chosen by 5-fold GROUPED CV (group = original image id).
  Review correction: the CV standardization is fitted inside each fold on the
  training rows of that fold (the old code used the full-train mean/std, so held-out
  groups participated in the preprocessing statistics).
- Baselines (frozen): selection pool {median, mean, pre_geom_ridge};
  controls {shuffle_feature, random_feature} (report only, not in selection).
- Metric: val MAE per dim; paired delta_i = |probe - t| - |base - t|;
  95% cluster bootstrap CI on mean(delta); the point estimate is the ORIGINAL
  sample mean(delta) (common.cluster_bootstrap_mean, review I04).
- Success (frozen): NOT near-constant AND rel_improvement >= 0.20 AND
  CI upper < 0 AND no single class contributes > 60% of the negative delta mass.
  The old success boolean omitted the near-constant condition (review section 3).
- Audit: v2_deltas.npz stores the per-row predictions/targets/deltas so
  verify_closure.py can recompute the point estimate directly.

The V2 supplementary figures that used to live in v_extra.py are now produced
here (probe-vs-head0 error, grouped MAE, target distributions).

Outputs: v2_metrics.json, v2_extra.json, v2_deltas.npz,
         v2_probe_vs_target.png, v2_error_boxplots.png, v2_class_breakdown.png,
         v2_error_vs_head0.png, v2_grouped_errors.png, v2_target_distributions.png
"""
from __future__ import annotations

import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.linear_model import Ridge  # noqa: E402

from common import (  # noqa: E402
    load_frozen_config, load_train, load_val_unified, make_sets, match_gt,
    mode_targets, cluster_bootstrap_mean, orig_ids, save_json, OUT_DIR,
    gt_geometry,
)

SEED = 20261119


def bin_idx(values, edges):
    return np.clip(np.searchsorted(edges, values, side="right") - 1, 0, len(edges) - 2)


def bin_labels(edges):
    out = []
    for i in range(len(edges) - 1):
        a, b = float(edges[i]), float(edges[i + 1])
        out.append(f">={a:g}" if (np.isinf(b) or b > 1e8) else f"[{a:g},{b:g})")
    return out


def grouped_cv_folds(groups, n_folds=5):
    """Deterministic grouped CV: groups sorted by row-count desc, round-robin to folds."""
    uniq, inv, cnts = np.unique(groups, return_inverse=True, return_counts=True)
    order = np.argsort(-cnts)
    folds = np.empty(len(uniq), dtype=int)
    for k, g in enumerate(order):
        folds[g] = k % n_folds
    return folds[inv]


def ridge_cv(X, y, folds, alpha_grid, n_folds=5):
    """Grouped-CV MAE per alpha with FOLD-WISE standardization (review section 3)."""
    cv = {}
    for a in alpha_grid:
        maes = []
        for f in range(n_folds):
            tr_m, te_m = folds != f, folds == f
            if te_m.sum() < 10:
                continue
            mu = X[tr_m].mean(0)
            sd = X[tr_m].std(0)
            sd[sd < 1e-8] = 1.0
            Xtr = (X[tr_m] - mu) / sd
            Xte = (X[te_m] - mu) / sd
            m = Ridge(alpha=a, fit_intercept=True)
            m.fit(Xtr, y[tr_m])
            maes.append(np.abs(m.predict(Xte) - y[te_m]).mean())
        cv[float(a)] = float(np.mean(maes))
    best = min(cv, key=cv.get)
    return best, cv


def main():
    cfg = load_frozen_config()
    v2c = cfg["v2"]
    v1c = cfg["v1"]
    alpha_grid = v2c["alpha_grid"]
    bs = v2c["bootstrap"]

    tr = load_train()
    va = load_val_unified()
    trs, vas = make_sets(tr), make_sets(va)

    mtr, mva = trs["pre"], vas["pre"]
    print(f"train pre-covered={int(mtr.sum())}  val pre-covered={int(mva.sum())}")

    Xtr = tr["head_in"][mtr]
    Xva = va["head_in"][mva]
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd[sd < 1e-8] = 1.0
    Xtr_s = (Xtr - mu) / sd
    Xva_s = (Xva - mu) / sd

    def targets(z, m):
        pre, gt = z["pre_box"][m], z["gt_box"][m]
        gtm, _ = match_gt(pre, gt)
        return mode_targets(pre, gtm)

    tw_tr, th_tr = targets(tr, mtr)
    tw_va, th_va = targets(va, mva)
    gtr = orig_ids(tr["patch"])[mtr]
    gva = orig_ids(va["patch"])[mva]
    cls_va = np.asarray(va["cls"])[mva]
    pre_idx = np.where(mva)[0]
    lost_m = vas["lost"][pre_idx]
    kept_m = vas["kept"][pre_idx]

    # group population metadata (val pre-covered space)
    gt_m, _ = match_gt(va["pre_box"][mva], va["gt_box"][mva])
    short, aspect = gt_geometry(gt_m)
    s_edges = v1c["short_bins_px"]
    a_edges = v1c["aspect_bins"]
    s_lab = bin_labels(s_edges)
    a_lab = bin_labels(a_edges)
    sb = bin_idx(short, s_edges)
    ab = bin_idx(aspect, a_edges)
    min_n = v1c["min_bin_n"]
    groups_meta = {
        "short": {lab: (sb == i) for i, lab in enumerate(s_lab)},
        "aspect": {lab: (ab == i) for i, lab in enumerate(a_lab)},
        "class": {str(c): (cls_va == c) for c in sorted(set(cls_va))},
    }

    folds_tr = grouped_cv_folds(gtr, 5)
    results = {}
    probe_preds, base_preds, targets_va = {}, {}, {}
    head0_err = {"mode_w": None, "mode_h": None}

    for dim, ttr, tva in (("mode_w", tw_tr, tw_va), ("mode_h", th_tr, th_va)):
        tstats = {
            "overall": {"n": len(tva), "mean": float(tva.mean()),
                        "median": float(np.median(tva)), "std": float(tva.std()),
                        "iqr": float(np.percentile(tva, 75) - np.percentile(tva, 25))},
        }
        tstats["overall"]["near_constant"] = bool(
            tstats["overall"]["iqr"] < v2c["target_near_constant_iqr"])
        for gname, gmask in (("lost", lost_m), ("kept", kept_m)):
            e = tva[gmask]
            tstats[gname] = {"n": int(gmask.sum()),
                             "iqr": float(np.percentile(e, 75) - np.percentile(e, 25)),
                             "std": float(e.std())}
            tstats[gname]["near_constant"] = bool(
                tstats[gname]["iqr"] < v2c["target_near_constant_iqr"])

        # ---- main probe (Ridge, fold-wise standardized grouped CV) ----
        best_a, cv_curve = ridge_cv(Xtr, ttr, folds_tr, alpha_grid)
        probe = Ridge(alpha=best_a, fit_intercept=True).fit(Xtr_s, ttr)
        pred_probe = probe.predict(Xva_s)

        # ---- baselines ----
        med_tr = float(np.median(ttr))
        mean_tr = float(ttr.mean())
        pg_tr = np.stack([tr["pre_box"][mtr][:, 2], tr["pre_box"][mtr][:, 3],
                          tr["pre_box"][mtr][:, 4]], -1)
        pg_va = np.stack([va["pre_box"][mva][:, 2], va["pre_box"][mva][:, 3],
                          va["pre_box"][mva][:, 4]], -1)
        pmu, psd = pg_tr.mean(0), pg_tr.std(0)
        psd[psd < 1e-8] = 1.0
        best_a_pg, cv_pg = ridge_cv(pg_tr, ttr, folds_tr, alpha_grid)
        pg = Ridge(alpha=best_a_pg, fit_intercept=True).fit((pg_tr - pmu) / psd, ttr)
        pred_pg = pg.predict((pg_va - pmu) / psd)

        rng = np.random.default_rng(SEED)
        perm = rng.permutation(len(ttr))
        sh = Ridge(alpha=best_a, fit_intercept=True).fit(Xtr_s, ttr[perm])
        pred_sh = sh.predict(Xva_s)
        Xrand = rng.normal(0.0, 1.0, size=Xtr.shape) * sd + mu
        Xrand_s = (Xrand - mu) / sd
        rf = Ridge(alpha=best_a, fit_intercept=True).fit(Xrand_s, ttr)
        pred_rf = rf.predict(Xva_s)

        preds = {
            "probe": pred_probe,
            "median": np.full(len(tva), med_tr),
            "mean": np.full(len(tva), mean_tr),
            "pre_geom_ridge": pred_pg,
            "shuffle_feature": pred_sh,
            "random_feature": pred_rf,
        }
        mae = {k: float(np.abs(p - tva).mean()) for k, p in preds.items()}

        pool = {
            "median": float(np.abs(np.full(len(ttr), med_tr) - ttr).mean()),
            "mean": float(np.abs(np.full(len(ttr), mean_tr) - ttr).mean()),
            "pre_geom_ridge": cv_pg[best_a_pg],
        }
        best_base = min(pool, key=pool.get)
        rel = 1.0 - mae["probe"] / mae[best_base]

        delta = np.abs(pred_probe - tva) - np.abs(preds[best_base] - tva)
        est, lo, hi, _ = cluster_bootstrap_mean(delta, gva, n_iter=bs["n_iter"],
                                                 seed=bs["seed"], ci=bs["ci"])
        point_rule = "mean of per-row paired delta on the original sample (common.cluster_bootstrap_mean)"

        neg_mass = -delta[np.where(delta < 0)].sum() if (delta < 0).any() else 0.0
        class_share = {}
        if neg_mass > 0:
            for c in np.unique(cls_va):
                m = np.where((cls_va == c) & (delta < 0))[0]
                class_share[str(c)] = float(-delta[m].sum() / neg_mass)
        top_cls, top_share = (max(class_share, key=class_share.get),
                              max(class_share.values())) if class_share else (None, 0.0)

        near_constant = bool(tstats["overall"]["near_constant"])
        success_components = {
            "not_near_constant": (not near_constant),
            "rel_improvement_ge_20pct": bool(rel >= v2c["rel_improvement_threshold"]),
            "ci_upper_below_zero": bool(hi < 0),
            "no_single_class_gt_60pct": bool(top_share < 0.60),
        }
        success = all(success_components.values())

        results[dim] = {
            "target_stats": tstats,
            "alpha_selected": best_a,
            "alpha_cv_curve": cv_curve,
            "cv_standardization": "fold-wise (train-fold mean/std fitted inside each CV fold)",
            "pre_geom_alpha": best_a_pg,
            "mae_val": mae,
            "train_pool_mae": pool,
            "best_trivial_baseline": best_base,
            "rel_improvement_vs_best_base": rel,
            "paired_delta_vs_best_base": {
                "mean": est, "ci_lo": lo, "ci_hi": hi,
                "statistic": v2c["ci_statistic"], "point_estimate_rule": point_rule,
                "n_iter": bs["n_iter"], "seed": bs["seed"], "unit": "original image id",
            },
            "class_negative_mass_share": dict(sorted(class_share.items(),
                                                     key=lambda kv: -kv[1])),
            "top_class": top_cls, "top_class_share": top_share,
            "success_components": success_components,
            "success": bool(success),
            "success_rule": v2c["success_rule"],
            "near_constant": near_constant,
            "probe_coef_top": {
                "top_pos": [int(i) for i in np.argsort(probe.coef_)[-5:][::-1]],
                "top_neg": [int(i) for i in np.argsort(probe.coef_)[:5]],
            },
        }
        probe_preds[dim] = pred_probe
        base_preds[dim] = np.asarray(preds[best_base])
        targets_va[dim] = tva
        # head0 error (same target/units) for the probe-vs-head0 figure
        pred_mode = (va["distance"][mva][:, 0] + va["distance"][mva][:, 2]
                     if dim == "mode_w" else
                     va["distance"][mva][:, 1] + va["distance"][mva][:, 3])
        head0_err[dim] = pred_mode.astype(np.float64) - tva
        print(f"[{dim}] alpha={best_a} MAE probe={mae['probe']:.4f} "
              f"best_base={best_base} ({mae[best_base]:.4f}) rel={rel:.3f} "
              f"meanDelta={est:+.4f} CI[{lo:+.4f},{hi:+.4f}] success={success}")

    save_json(results, "v2_metrics.json")
    np.savez_compressed(
        OUT_DIR / "v2_deltas.npz",
        target_w=targets_va["mode_w"], target_h=targets_va["mode_h"],
        probe_pred_w=probe_preds["mode_w"], probe_pred_h=probe_preds["mode_h"],
        base_pred_w=base_preds["mode_w"], base_pred_h=base_preds["mode_h"],
        delta_mode_w=np.abs(probe_preds["mode_w"] - targets_va["mode_w"])
        - np.abs(base_preds["mode_w"] - targets_va["mode_w"]),
        delta_mode_h=np.abs(probe_preds["mode_h"] - targets_va["mode_h"])
        - np.abs(base_preds["mode_h"] - targets_va["mode_h"]),
        row_idx=pre_idx.astype(np.int64),
    )

    # ---------------- supplementary figures / JSON (absorbed from v_extra.py) ----
    v2x = {"per_row": {}, "grouped": {}, "meta": {
        "row_set": "pre-covered (val)", "alpha": {d: results[d]["alpha_selected"] for d in results},
        "grouped_note": "probe vs train-median baseline; MAE per dimension inside each group",
        "tab_note": "classes with >= min_bin_n rows are reported; grouped values are the evidence "
                    "for the report (do not claim 'all groups flat')",
    }}
    for dim in ("mode_w", "mode_h"):
        pe = np.abs(probe_preds[dim] - targets_va[dim])
        he = np.abs(head0_err[dim])
        v2x["per_row"][dim] = {
            "n": int(len(pe)),
            "mae_probe": float(pe.mean()),
            "mae_head0": float(he.mean()),
            "median_abs_probe_err": float(np.median(pe)),
            "median_abs_head0_err": float(np.median(he)),
            "spearman_abs_probe_vs_abs_head0": float(
                np.corrcoef(np.argsort(np.argsort(pe)), np.argsort(np.argsort(he)))[0, 1]),
        }

    # fig: probe error vs head0 error (subsampled)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    rng = np.random.default_rng(SEED)
    sub = rng.choice(len(probe_preds["mode_w"]), size=min(8000, len(probe_preds["mode_w"])),
                     replace=False)
    for ax, dim in zip(axes, ("mode_w", "mode_h")):
        pe = np.abs(probe_preds[dim] - targets_va[dim])[sub]
        he = np.abs(head0_err[dim])[sub]
        ax.scatter(he, pe, s=3, alpha=0.25)
        lim = max(np.percentile(he, 99.5), np.percentile(pe, 99.5))
        ax.plot([0, lim], [0, lim], "k--", lw=0.8)
        ax.set_xlabel(f"|head0 err| ({dim})")
        ax.set_ylabel(f"|probe err| ({dim})")
        ax.set_xlim(0, lim)
        ax.set_ylim(0, lim)
        ax.set_title(f"V2  probe vs head0 error, {dim}\n"
                     f"MAE {v2x['per_row'][dim]['mae_probe']:.3f} vs "
                     f"{v2x['per_row'][dim]['mae_head0']:.3f}")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "v2_error_vs_head0.png", dpi=150)
    plt.close(fig)

    # fig: grouped MAE (probe vs median baseline), short / aspect / class
    med_vals = {d: float(np.median(targets_va[d])) for d in targets_va}
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for ax, gname in zip(axes, ("short", "aspect", "class")):
        xs, prow, pbase, ns = [], [], [], []
        for lab, mask in groups_meta[gname].items():
            n = int(mask.sum())
            if n < min_n:
                continue
            pw = float(np.abs(probe_preds["mode_w"][mask] - targets_va["mode_w"][mask]).mean())
            ph = float(np.abs(probe_preds["mode_h"][mask] - targets_va["mode_h"][mask]).mean())
            bw = float(np.abs(med_vals["mode_w"] - targets_va["mode_w"][mask]).mean())
            bh = float(np.abs(med_vals["mode_h"] - targets_va["mode_h"][mask]).mean())
            v2x["grouped"].setdefault(gname, {})[str(lab)] = {
                "n": n, "mae_probe_w": pw, "mae_median_w": bw,
                "mae_probe_h": ph, "mae_median_h": bh,
                "delta_probe_minus_median_w": pw - bw,
                "delta_probe_minus_median_h": ph - bh,
            }
            xs.append(lab)
            prow.append((pw + ph) / 2)
            pbase.append((bw + bh) / 2)
            ns.append(n)
        xx = np.arange(len(xs))
        ax.bar(xx - 0.2, pbase, 0.4, label="median baseline", color="gray", alpha=0.7)
        ax.bar(xx + 0.2, prow, 0.4, label="probe", color="tab:blue", alpha=0.8)
        ax.set_xticks(xx, xs, rotation=45, ha="right", fontsize=7)
        ax.set_ylabel("mean MAE (w,h)")
        ax.set_title(f"V2  grouped error: {gname}")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "v2_grouped_errors.png", dpi=150)
    plt.close(fig)

    # fig: target distributions (pre-covered)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, dim in zip(axes, ("mode_w", "mode_h")):
        for gname, gm, color in (("lost", lost_m, "tab:red"),
                                 ("kept", kept_m, "tab:green")):
            ax.hist(targets_va[dim][gm], bins=60, alpha=0.5, label=gname,
                    color=color, density=True)
        ax.axvline(float(np.median(targets_va[dim])), color="k", ls="--", lw=0.8)
        ax.set_xlabel(f"diagnostic target {dim}")
        ax.set_ylabel("density")
        ax.set_title(f"V2  target distribution {dim}")
        ax.legend()
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "v2_target_distributions.png", dpi=150)
    plt.close(fig)
    save_json(v2x, "v2_extra.json")

    # ---------------- original figures ----------------
    def fit_probe(dim):
        ttr = tw_tr if dim == "mode_w" else th_tr
        a = results[dim]["alpha_selected"]
        return Ridge(alpha=a, fit_intercept=True).fit(Xtr_s, ttr)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, (dim, color) in zip(axes, (("mode_w", "tab:blue"), ("mode_h", "tab:red"))):
        tva = targets_va[dim]
        probe = fit_probe(dim)
        pred = probe.predict(Xva_s)
        ax.scatter(tva[kept_m], pred[kept_m], s=4, alpha=0.35, color="tab:green", label="kept")
        ax.scatter(tva[lost_m], pred[lost_m], s=4, alpha=0.35, color="tab:red", label="lost")
        lim = max(np.abs(tva).max(), np.abs(pred).max()) * 1.05
        ax.plot([-lim, lim], [-lim, lim], "k--", lw=0.8)
        ax.set_xlabel("target (mode)")
        ax.set_ylabel("probe prediction")
        ax.set_title(f"V2  ridge probe vs target: {dim}\n"
                     f"MAE {results[dim]['mae_val']['probe']:.3f} vs base "
                     f"{results[dim]['mae_val'][results[dim]['best_trivial_baseline']]:.3f}")
        ax.legend()
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "v2_probe_vs_target.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, dim in zip(axes, ("mode_w", "mode_h")):
        tva = targets_va[dim]
        ttr = tw_tr if dim == "mode_w" else th_tr
        pred = fit_probe(dim).predict(Xva_s)
        data = {
            "probe": np.abs(pred - tva),
            "median": np.abs(np.full(len(tva), np.median(ttr)) - tva),
            "mean": np.abs(np.full(len(tva), ttr.mean()) - tva),
        }
        ax.boxplot([data[k] for k in data], tick_labels=list(data.keys()), showfliers=False)
        ax.set_ylabel("|pred - target| (MAE in v2_metrics.json)")
        ax.set_title(f"V2  {dim}: error vs trivial baselines")
        ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "v2_error_boxplots.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for ax, dim in zip(axes, ("mode_w", "mode_h")):
        shares = results[dim]["class_negative_mass_share"]
        items = list(shares.items())[:10]
        ax.barh([c for c, _ in items], [s for _, s in items], color="tab:purple")
        ax.axvline(0.60, color="r", ls="--", lw=0.8, label="60% driver threshold")
        ax.set_xlabel("share of negative paired-delta mass")
        ax.set_title(f"V2  {dim}: class contribution to improvement")
        ax.legend()
        ax.grid(alpha=0.3, axis="x")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "v2_class_breakdown.png", dpi=150)
    plt.close(fig)

    print("V2 done")


if __name__ == "__main__":
    main()
