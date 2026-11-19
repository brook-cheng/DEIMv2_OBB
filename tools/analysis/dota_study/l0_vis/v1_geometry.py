"""V1: L0 mode error as a common-mode geometry surface (plan v1.3 section 2).

error = pred_mode - diagnostic_target_mode
  pred_mode  = (d0+d2, d1+d3) from the L0 decoded 4-distances (NPZ 'distance')
  target     = S*(GT_matched/pre - 1), S=4, GT matched to pre via OBB-equivalent
               representation (plan 1.6.2)

Outputs: v1_metrics.json, v1_heatmap_werr.png, v1_heatmap_herr.png,
v1_trends.png, v1_distributions.png
"""
from __future__ import annotations

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common import (  # noqa: E402
    OUT_DIR, load_frozen_config, load_val_unified, make_sets, match_gt,
    mode_targets, modes_from_4_np, gt_geometry, cluster_bootstrap_mean,
    spearman, orig_ids, save_json,
)


def bin_idx(values, edges):
    idx = np.searchsorted(edges, values, side="right") - 1
    return np.clip(idx, 0, len(edges) - 2)


def bin_labels(edges):
    labels = []
    for i in range(len(edges) - 1):
        a, b = edges[i], edges[i + 1]
        if np.isinf(b):
            labels.append(f">={int(a)}")
        else:
            labels.append(f"[{int(a)},{int(b)})")
    return labels


def main():
    cfg = load_frozen_config()
    v1c = cfg["v1"]
    z = load_val_unified()
    sets = make_sets(z)
    pre, gt = z["pre_box"], z["gt_box"]
    dist4 = z["distance"][:, :4]

    gt_m, swapped = match_gt(pre, gt)
    tw, th = mode_targets(pre, gt_m)
    pw, ph = modes_from_4_np(dist4)
    ew, eh = pw - tw, ph - th

    short, aspect = gt_geometry(gt_m)
    sb = bin_idx(short, v1c["short_bins_px"])
    ab = bin_idx(aspect, v1c["aspect_bins"])
    s_labels = bin_labels(v1c["short_bins_px"])
    a_labels = bin_labels(v1c["aspect_bins"])

    out_dir = OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---------- 2D heatmap: median error per (short x aspect) bin ----------
    def surface(err, mask):
        ns = []
        med = np.full((len(s_labels), len(a_labels)), np.nan)
        iqr = np.full((len(s_labels), len(a_labels)), np.nan)
        for i in range(len(s_labels)):
            for j in range(len(a_labels)):
                m = mask & (sb == i) & (ab == j)
                n = int(m.sum())
                ns.append(n)
                if n >= v1c["min_bin_n"]:
                    q75, q25 = np.percentile(err[m], [75, 25])
                    med[i, j] = np.median(err[m])
                    iqr[i, j] = q75 - q25
        return med, iqr, np.array(ns)

    pre_mask = sets["pre"]
    mw2d, iqw2d, nw2d = surface(ew, pre_mask)
    mh2d, iqh2d, nh2d = surface(eh, pre_mask)

    def plot_surface(med, iqr, ns, title, fname):
        fig, ax = plt.subplots(figsize=(7.5, 5.5))
        vmax = max(np.nanmax(np.abs(med)), 0.1)
        im = ax.imshow(np.where(np.isnan(med), np.nan, med), cmap="RdBu_r",
                       vmin=-vmax, vmax=vmax, aspect="auto", origin="lower")
        ax.set_xticks(range(len(a_labels)), a_labels, rotation=45)
        ax.set_yticks(range(len(s_labels)), [f"short {l} px" for l in s_labels])
        for i in range(len(s_labels)):
            for j in range(len(a_labels)):
                if ns[i * len(a_labels) + j] >= v1c["min_bin_n"]:
                    txt = f"med {med[i, j]:+.2f}\nIQR {iqr[i, j]:.2f}\nn={ns[i*len(a_labels)+j]}"
                    ax.text(j, i, txt, ha="center", va="center", fontsize=6.5,
                            color="black" if abs(med[i, j]) < vmax * 0.5 else "white")
                else:
                    ax.text(j, i, f"n={ns[i*len(a_labels)+j]}\n(too few)",
                            ha="center", va="center", fontsize=6, color="gray")
        ax.set_title(title)
        ax.set_xlabel("aspect ratio (matched GT)")
        fig.colorbar(im, ax=ax, label="median (pred - target) in distance units")
        fig.tight_layout()
        fig.savefig(out_dir / fname, dpi=150)
        plt.close(fig)

    plot_surface(mw2d, iqw2d, nw2d,
                 "V1  width mode error (pred - target)  by GT short x aspect",
                 "v1_heatmap_werr.png")
    plot_surface(mh2d, iqh2d, nh2d,
                 "V1  height mode error (pred - target)  by GT short x aspect",
                 "v1_heatmap_herr.png")

    # ---------- 1D trends with cluster-bootstrap CI ----------
    groups = orig_ids(z["patch"])
    trends = {}
    for name, err in (("w_err", ew), ("h_err", eh)):
        per_bin = {}
        for i, lab in enumerate(s_labels):
            m = pre_mask & (sb == i)
            n = int(m.sum())
            if n < v1c["min_bin_n"]:
                continue
            est, lo, hi, _ = cluster_bootstrap_mean(err[m], groups[m], n_iter=1000)
            per_bin[lab] = {"n": n, "median": float(np.median(err[m])),
                            "mean": est, "ci_lo": lo, "ci_hi": hi,
                            "p10": float(np.percentile(err[m], 10)),
                            "p90": float(np.percentile(err[m], 90))}
        trends[name] = per_bin

    # ---------- distributions & group splits ----------
    dist_stats = {}
    for gname, gmask in (("pre_covered", pre_mask), ("lost", sets["lost"]),
                         ("kept", sets["kept"])):
        for name, err in (("w_err", ew), ("h_err", eh)):
            e = err[gmask]
            dist_stats[f"{gname}_{name}"] = {
                "n": int(gmask.sum()),
                "mean": float(e.mean()), "median": float(np.median(e)),
                "std": float(e.std()), "p10": float(np.percentile(e, 10)),
                "p50": float(np.median(e)), "p90": float(np.percentile(e, 90)),
                "iqr": float(np.percentile(e, 75) - np.percentile(e, 25)),
            }

    # ---------- headline metrics ----------
    metrics = {
        "n_rows_total": int(len(ew)),
        "n_pre_covered": int(pre_mask.sum()),
        "n_lost": int(sets["lost"].sum()),
        "n_kept": int(sets["kept"].sum()),
        "swap_rate_diag": float(swapped[pre_mask].mean()),
        "werr": dist_stats["pre_covered_w_err"],
        "herr": dist_stats["pre_covered_h_err"],
        "trends_by_short": trends,
        "spearman_short_werr": spearman(short[pre_mask], ew[pre_mask]),
        "spearman_short_herr": spearman(short[pre_mask], eh[pre_mask]),
        "spearman_aspect_werr": spearman(aspect[pre_mask], ew[pre_mask]),
        "spearman_aspect_herr": spearman(aspect[pre_mask], eh[pre_mask]),
        "sign_agreement_wh": float((np.sign(ew[pre_mask]) == np.sign(eh[pre_mask])).mean()),
        "frac_werr_gt_1": float((ew[pre_mask] > 1.0).mean()),
        "frac_werr_lt_-1": float((ew[pre_mask] < -1.0).mean()),
        "frac_herr_gt_1": float((eh[pre_mask] > 1.0).mean()),
        "frac_herr_lt_-1": float((eh[pre_mask] < -1.0).mean()),
        "bin_equal_mean_werr": float(np.nanmean(mw2d)),
        "bin_equal_mean_herr": float(np.nanmean(mh2d)),
        "sample_weighted_mean_werr": float(ew[pre_mask].mean()),
        "sample_weighted_mean_herr": float(eh[pre_mask].mean()),
    }
    save_json(metrics, "v1_metrics.json")

    # ---------- trend figure ----------
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, (name, color, lab) in zip(axes,
                                      (("w_err", "tab:blue", "width mode"),
                                       ("h_err", "tab:red", "height mode"))):
        labs = list(trends[name].keys())
        xs = range(len(labs))
        means = [trends[name][l]["mean"] for l in labs]
        los = [trends[name][l]["ci_lo"] for l in labs]
        his = [trends[name][l]["ci_hi"] for l in labs]
        medians = [trends[name][l]["median"] for l in labs]
        ns = [trends[name][l]["n"] for l in labs]
        ax.errorbar(xs, means, yerr=[np.array(means) - np.array(los),
                                     np.array(his) - np.array(means)],
                    fmt="none", color=color, alpha=0.4, capsize=4)
        ax.plot(xs, medians, "o-", color=color, label="median")
        for x, n in zip(xs, ns):
            ax.text(x, -0.05, f"n={n}", ha="center", fontsize=7, color="gray")
        ax.axhline(0, color="k", lw=0.7, ls="--")
        ax.set_xticks(xs, labs)
        ax.set_ylabel("pred - target (distance units)")
        ax.set_xlabel(f"GT short side (px)\n{lab} error")
        ax.legend()
        ax.grid(alpha=0.3)
    fig.suptitle("V1  mode error trend by GT short side (cluster-bootstrap 95% CI on mean)")
    fig.tight_layout()
    fig.savefig(out_dir / "v1_trends.png", dpi=150)
    plt.close(fig)

    # ---------- distribution figure ----------
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, (name, color) in zip(axes, (("w_err", "tab:blue"), ("h_err", "tab:red"))):
        for gname, ls_ in (("lost", "--"), ("kept", "-")):
            e = (ew if name == "w_err" else eh)[sets[gname]]
            ax.hist(e, bins=60, alpha=0.5, label=gname, ls=ls_)
        ax.axvline(0, color="k", lw=0.7, ls=":")
        ax.set_xlabel(f"pred - target ({name})")
        ax.set_ylabel("count")
        ax.legend()
        ax.grid(alpha=0.3)
    fig.suptitle("V1  mode error distributions (lost vs kept)")
    fig.tight_layout()
    fig.savefig(out_dir / "v1_distributions.png", dpi=150)
    plt.close(fig)

    print("V1 done")
    print(f"  pre_covered={metrics['n_pre_covered']} lost={metrics['n_lost']} kept={metrics['n_kept']}")
    print(f"  w_err: med={metrics['werr']['median']:+.3f} IQR={metrics['werr']['iqr']:.3f} "
          f"frac>|1|={(metrics['frac_werr_gt_1']+metrics['frac_werr_lt_-1']):.3f}")
    print(f"  h_err: med={metrics['herr']['median']:+.3f} IQR={metrics['herr']['iqr']:.3f} "
          f"frac>|1|={(metrics['frac_herr_gt_1']+metrics['frac_herr_lt_-1']):.3f}")
    print(f"  swap rate (diag rep used): {metrics['swap_rate_diag']:.3f}")


if __name__ == "__main__":
    main()
