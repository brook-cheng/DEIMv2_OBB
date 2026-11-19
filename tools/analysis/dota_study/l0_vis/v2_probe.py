"""V2: linear probe on head_in -> diagnostic mode target (plan v1.3 section 3).

- Feature: head_in (256), standardized with TRAIN mean/std.
- Target: mode_w*, mode_h* = S*(GT_matched/pre - 1), per dimension, pre-covered rows.
- Fit: Ridge on train, alpha chosen by 5-fold GROUPED CV (group = original image id).
- Baselines (frozen): selection pool {median, mean, pre_geom_ridge};
  controls {shuffle_feature, random_feature} (report only, not in selection).
- Metric: val MAE per dim; paired delta_i = |probe - t| - |base - t|;
  95% cluster bootstrap CI on mean(delta) (C03: mean, not median).
- Success (frozen): rel_improvement >= 0.20 AND CI upper < 0 AND no single class
  contributes > 60% of the negative delta mass.
- Target near-constant check: IQR < 0.2 -> flag "uninterpretable".

Outputs: v2_metrics.json, v2_probe_vs_target.png, v2_error_boxplots.png,
v2_class_breakdown.png
"""
from __future__ import annotations

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.linear_model import Ridge  # noqa: E402

from common import (  # noqa: E402
    load_frozen_config, load_train, load_val_unified, make_sets, match_gt,
    mode_targets, cluster_bootstrap_mean, orig_ids, save_json, OUT_DIR,
)

SEED = 20261119


def grouped_cv_folds(groups, n_folds=5):
    """Deterministic grouped CV: groups sorted by row-count desc, round-robin to folds."""
    uniq, inv, cnts = np.unique(groups, return_inverse=True, return_counts=True)
    order = np.argsort(-cnts)  # largest groups first
    folds = np.empty(len(uniq), dtype=int)
    for k, g in enumerate(order):
        folds[g] = k % n_folds
    return folds[inv]


def std_fit_stats(X):
    mu = X.mean(0)
    sd = X.std(0)
    sd[sd < 1e-8] = 1.0
    return mu, sd


def ridge_cv(X, y, folds, alpha_grid, n_folds=5):
    """Grouped-CV MAE per alpha; returns (best_alpha, cv_curve)."""
    cv = {}
    for a in alpha_grid:
        maes = []
        for f in range(n_folds):
            tr, te = folds != f, folds == f
            if te.sum() < 10:
                continue
            m = Ridge(alpha=a, fit_intercept=True)
            m.fit(X[tr], y[tr])
            maes.append(np.abs(m.predict(X[te]) - y[te]).mean())
        cv[float(a)] = float(np.mean(maes))
    best = min(cv, key=cv.get)
    return best, cv


def main():
    cfg = load_frozen_config()
    v2c = cfg["v2"]
    alpha_grid = v2c["alpha_grid"]
    bs = v2c["bootstrap"]

    tr = load_train()
    va = load_val_unified()
    trs, vas = make_sets(tr), make_sets(va)

    # ---- populations: pre-covered rows ----
    mtr, mva = trs["pre"], vas["pre"]
    print(f"train pre-covered={int(mtr.sum())}  val pre-covered={int(mva.sum())}")

    # ---- features / targets ----
    Xtr = tr["head_in"][mtr]
    Xva = va["head_in"][mva]
    mu, sd = std_fit_stats(Xtr)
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
    cls_va = va["cls"][mva]
    # subpopulation masks expressed in the pre-covered row space
    pre_idx = np.where(mva)[0]
    lost_m = vas["lost"][pre_idx]
    kept_m = vas["kept"][pre_idx]

    folds_tr = grouped_cv_folds(gtr, 5)
    results = {}

    for dim, (ttr, tva, tv_tr, tv_va) in (
        ("mode_w", (tw_tr, tw_va, tw_tr, tw_va)),
        ("mode_h", (th_tr, th_va, th_tr, th_va)),
    ):
        # target distribution check (frozen IQR threshold)
        tstats = {
            "overall": {"n": len(tva), "mean": float(tva.mean()),
                        "median": float(np.median(tva)), "std": float(tva.std()),
                        "iqr": float(np.percentile(tva, 75) - np.percentile(tva, 25))},
        }
        tstats["overall"]["near_constant"] = bool(tstats["overall"]["iqr"] < v2c["target_near_constant_iqr"])
        for gname, gmask in (("lost", lost_m), ("kept", kept_m)):
            e = tva[gmask]
            tstats[gname] = {"n": int(gmask.sum()),
                             "iqr": float(np.percentile(e, 75) - np.percentile(e, 25)),
                             "std": float(e.std())}
            tstats[gname]["near_constant"] = bool(tstats[gname]["iqr"] < v2c["target_near_constant_iqr"])

        # ---- main probe (Ridge, grouped CV) ----
        best_a, cv_curve = ridge_cv(Xtr_s, ttr, folds_tr, alpha_grid)
        probe = Ridge(alpha=best_a, fit_intercept=True).fit(Xtr_s, ttr)
        pred_probe = probe.predict(Xva_s)

        # ---- baselines ----
        med_tr = float(np.median(ttr))
        mean_tr = float(ttr.mean())
        # pre_geom ridge
        pg_tr = np.stack([tr["pre_box"][mtr][:, 2], tr["pre_box"][mtr][:, 3],
                          tr["pre_box"][mtr][:, 4]], -1)
        pg_va = np.stack([va["pre_box"][mva][:, 2], va["pre_box"][mva][:, 3],
                          va["pre_box"][mva][:, 4]], -1)
        pmu, psd = std_fit_stats(pg_tr)
        pg_tr_s, pg_va_s = (pg_tr - pmu) / psd, (pg_va - pmu) / psd
        best_a_pg, cv_pg = ridge_cv(pg_tr_s, ttr, folds_tr, alpha_grid)
        pg = Ridge(alpha=best_a_pg, fit_intercept=True).fit(pg_tr_s, ttr)
        pred_pg = pg.predict(pg_va_s)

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

        # best trivial baseline: lowest TRAIN (CV) MAE among selection pool
        pool = {
            "median": float(np.abs(np.full(len(ttr), med_tr) - ttr).mean()),
            "mean": float(np.abs(np.full(len(ttr), mean_tr) - ttr).mean()),
            "pre_geom_ridge": cv_pg[best_a_pg],
        }
        best_base = min(pool, key=pool.get)
        rel = 1.0 - mae["probe"] / mae[best_base]

        # paired delta vs best base + cluster bootstrap CI on mean delta
        delta = np.abs(pred_probe - tva) - np.abs(preds[best_base] - tva)
        est, lo, hi, _ = cluster_bootstrap_mean(delta, gva, n_iter=bs["n_iter"],
                                                 seed=bs["seed"], ci=bs["ci"])

        # class driver: share of negative delta mass
        neg_mass = -delta[np.where(delta < 0)].sum() if (delta < 0).any() else 0.0
        class_share = {}
        if neg_mass > 0:
            for c in np.unique(cls_va):
                m = np.where((cls_va == c) & (delta < 0))[0]
                class_share[str(c)] = float(-delta[m].sum() / neg_mass)
        top_cls, top_share = (max(class_share, key=class_share.get),
                              max(class_share.values())) if class_share else (None, 0.0)

        success = (
            rel >= v2c["rel_improvement_threshold"]
            and hi < 0
            and top_share < 0.60
        )

        results[dim] = {
            "target_stats": tstats,
            "alpha_selected": best_a,
            "alpha_cv_curve": cv_curve,
            "pre_geom_alpha": best_a_pg,
            "mae_val": mae,
            "train_pool_mae": pool,
            "best_trivial_baseline": best_base,
            "rel_improvement_vs_best_base": rel,
            "paired_delta_vs_best_base": {"mean": est, "ci_lo": lo, "ci_hi": hi,
                                          "statistic": v2c["ci_statistic"],
                                          "n_iter": bs["n_iter"]},
            "class_negative_mass_share": dict(sorted(class_share.items(),
                                                     key=lambda kv: -kv[1])),
            "top_class": top_cls, "top_class_share": top_share,
            "success": bool(success),
            "success_rule": v2c["success_rule"],
            "probe_coef_top": {
                "top_pos": [int(i) for i in np.argsort(probe.coef_)[-5:][::-1]],
                "top_neg": [int(i) for i in np.argsort(probe.coef_)[:5]],
            },
        }
        print(f"[{dim}] alpha={best_a} MAE probe={mae['probe']:.4f} "
              f"best_base={best_base} ({mae[best_base]:.4f}) rel={rel:.3f} "
              f"meanΔ={est:+.4f} CI[{lo:+.4f},{hi:+.4f}] success={success}")

    save_json(results, "v2_metrics.json")

    # ---------------- figures ----------------
    def fit_probe(dim):
        ttr = tw_tr if dim == "mode_w" else th_tr
        a = results[dim]["alpha_selected"]
        return Ridge(alpha=a, fit_intercept=True).fit(Xtr_s, ttr)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, (dim, color) in zip(axes, (("mode_w", "tab:blue"), ("mode_h", "tab:red"))):
        tva = tw_va if dim == "mode_w" else th_va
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

    # boxplots of |error| (trivial baselines only; controls omitted for readability)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, dim in zip(axes, ("mode_w", "mode_h")):
        tva = tw_va if dim == "mode_w" else th_va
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

    # per-class negative delta mass
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for ax, dim in zip(axes, ("mode_w", "mode_h")):
        shares = results[dim]["class_negative_mass_share"]
        items = list(shares.items())[:10]
        ax.barh([c for c, _ in items], [s for _, s in items], color="tab:purple")
        ax.axvline(0.60, color="r", ls="--", lw=0.8, label="60% driver threshold")
        ax.set_xlabel("share of negative paired-Δ mass")
        ax.set_title(f"V2  {dim}: class contribution to improvement")
        ax.legend()
        ax.grid(alpha=0.3, axis="x")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "v2_class_breakdown.png", dpi=150)
    plt.close(fig)

    print("V2 done")


if __name__ == "__main__":
    main()
