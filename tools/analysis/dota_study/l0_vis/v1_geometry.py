"""V1: L0 mode error as a common-mode geometry surface (plan v1.3 section 2;
corrected per review 20261120_0929 §3).

error = pred_mode - diagnostic_target_mode
  pred_mode  = (d0+d2, d1+d3) from the L0 decoded 4-distances (NPZ 'distance')
  target     = S*(GT_matched/pre - 1), S=4, GT matched to pre via OBB-equivalent
               representation (plan 1.6.2)

Review corrections:
  * bin labels are formatted as floats (aspect bins: [1,1.5), [1.5,2), ...);
  * the old ``bin_equal_mean_*`` (mean of per-bin medians) is renamed
    ``bin_median_mean_*``; a real equal-weight-per-bin mean is added as
    ``bin_equal_mean_*``; ``sample_weighted_mean_*`` is kept.  The three are
    different statistics and must not be interchanged;
  * per-class size trends are produced here (no dependency on v_extra.py) with a
    ``per_class_summary`` that records whether each class actually converges /
    reverses with size -- the report must not claim "all classes consistent".

Outputs: v1_metrics.json, v1_extra.json, v1_heatmap_werr.png,
         v1_heatmap_herr.png, v1_trends.png, v1_distributions.png,
         v1_trends_by_class.png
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
    """Float-formatted bin labels (aspect 1.5 stays 1.5, no [1,1))."""
    labels = []
    for i in range(len(edges) - 1):
        a, b = float(edges[i]), float(edges[i + 1])
        if np.isinf(b) or b > 1e8:
            labels.append(f">={a:g}")
        else:
            labels.append(f"[{a:g},{b:g})")
    return labels


def main():
    cfg = load_frozen_config()
    v1c = cfg["v1"]
    min_n = v1c["min_bin_n"]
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
    pre_mask = sets["pre"]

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
                if n >= min_n:
                    q75, q25 = np.percentile(err[m], [75, 25])
                    med[i, j] = np.median(err[m])
                    iqr[i, j] = q75 - q25
        return med, iqr, np.array(ns)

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
                if ns[i * len(a_labels) + j] >= min_n:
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

    # ---------- 1D trends with cluster-bootstrap CI (point = original mean) ----------
    groups = orig_ids(z["patch"])
    trends = {}
    for name, err in (("w_err", ew), ("h_err", eh)):
        per_bin = {}
        for i, lab in enumerate(s_labels):
            m = pre_mask & (sb == i)
            n = int(m.sum())
            if n < min_n:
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

    # ---------- distinct weighting statistics (review §3) ----------
    bin_median_mean_w = float(np.nanmean(mw2d))     # mean over 2D bins of per-bin medians
    bin_median_mean_h = float(np.nanmean(mh2d))
    # true equal-weight-per-size-bin mean (short bins, matched GT definition)
    def bin_equal_mean(err):
        vals = []
        for i in range(len(s_labels)):
            m = pre_mask & (sb == i)
            if int(m.sum()) < min_n:
                continue
            vals.append(float(err[m].mean()))
        return float(np.mean(vals)) if vals else float("nan")
    bin_equal_w = bin_equal_mean(ew)
    bin_equal_h = bin_equal_mean(eh)

    # ---------- headline metrics ----------
    metrics = {
        "n_rows_total": int(len(ew)),
        "n_pre_covered": int(pre_mask.sum()),
        "n_lost": int(sets["lost"].sum()),
        "n_kept": int(sets["kept"].sum()),
        "swap_rate_diag": float(swapped[pre_mask].mean()),
        "short_bin_labels": s_labels,
        "aspect_bin_labels": a_labels,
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
        # three distinct statistics, explicitly named (review §3):
        "bin_median_mean_werr": bin_median_mean_w,
        "bin_median_mean_herr": bin_median_mean_h,
        "bin_equal_mean_werr": bin_equal_w,
        "bin_equal_mean_herr": bin_equal_h,
        "sample_weighted_mean_werr": float(ew[pre_mask].mean()),
        "sample_weighted_mean_herr": float(eh[pre_mask].mean()),
        "statistic_notes": {
            "bin_median_mean": "mean over short x aspect 2D bins of the per-bin MEDIAN (min_bin_n applied); this is the old bin_equal_mean value, renamed",
            "bin_equal_mean": "mean over short-side bins of the per-bin MEAN (equal weight per short bin)",
            "sample_weighted_mean": "overall row-weighted mean",
        },
    }
    save_json(metrics, "v1_metrics.json")

    # ---------- per-class size trends + summary (review §3 / I08) ----------
    cls = np.asarray(z["cls"])
    v1x = {"per_class_short_trend": {},
           "per_class_summary": {},
           "global": {"min_class_n": 200, "min_bin_n": min_n}}
    global_counts = {"n_classes": 0, "w_converging": 0, "w_not_converging": 0,
                     "h_converging": 0, "h_not_converging": 0}
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    classes = [c for c in sorted(set(cls[pre_mask]))
               if int((pre_mask & (cls == c)).sum()) >= 200]
    for ax, (name, err) in zip(axes, (("w_err", ew), ("h_err", eh))):
        for ci, c in enumerate(classes):
            cm = pre_mask & (cls == c)
            xs, ys, ns = [], [], []
            for i, lab in enumerate(s_labels):
                m = cm & (sb == i)
                if int(m.sum()) >= min_n:
                    xs.append(i)
                    ys.append(float(np.median(err[m])))
                    ns.append(int(m.sum()))
            if len(xs) < 2:
                continue
            ax.plot(xs, ys, "o-", ms=3, color=colors[ci % 10],
                    label=f"{c} (n={int(cm.sum())})", alpha=0.85)
            series = {s_labels[i]: y for i, y in zip(xs, ys)}
            v1x["per_class_short_trend"].setdefault(name, {})[c] = series
        ax.axhline(0, color="k", ls="--", lw=0.7)
        ax.set_xticks(range(len(s_labels)), s_labels, fontsize=8)
        ax.set_xlabel("GT short side (px)")
        ax.set_ylabel("median (pred - target)")
        ax.set_title(f"V1  {name} by class and GT short side (pre-covered)")
        ax.legend(fontsize=6, ncol=2)
        ax.grid(alpha=0.3)

    # per-class convergence flags: compare |median error| of first vs last usable bin
    for ci, c in enumerate(classes):
        cm = pre_mask & (cls == c)
        rec = {"n": int(cm.sum())}
        for name, err, conv_key, nonconv_key in (
                ("w_err", ew, "w_converging", "w_not_converging"),
                ("h_err", eh, "h_converging", "h_not_converging")):
            xs, ys = [], []
            for i, lab in enumerate(s_labels):
                m = cm & (sb == i)
                if int(m.sum()) >= min_n:
                    xs.append(lab)
                    ys.append(float(np.median(err[m])))
            rec[name] = {"bins": xs, "median": ys}
            if len(ys) >= 2:
                first, last = abs(ys[0]), abs(ys[-1])
                rec[name]["abs_first"] = first
                rec[name]["abs_last"] = last
                rec[name]["converging"] = bool(last < first)
                rec[name]["sign_reversed"] = bool(np.sign(ys[0]) != np.sign(ys[-1]))
                if last < first:
                    global_counts[conv_key] += 1
                else:
                    global_counts[nonconv_key] += 1
        v1x["per_class_summary"][c] = rec
    global_counts["n_classes"] = len(classes)
    v1x["global"].update(global_counts)
    v1x["class_note"] = ("classes with >=200 pre-covered rows; convergence = |median err| of the "
                         "last usable size bin smaller than the first; sign_reversed flags a "
                         "sign change across bins. Not all classes follow one direction.")
    fig.tight_layout()
    fig.savefig(out_dir / "v1_trends_by_class.png", dpi=150)
    plt.close(fig)
    save_json(v1x, "v1_extra.json")

    # ---------- trend figure (CI is on the MEAN, median plotted separately) ----------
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
                    fmt="none", color=color, alpha=0.4, capsize=4,
                    label="mean, 95% cluster-bootstrap CI")
        ax.plot(xs, medians, "o-", color=color, label="median")
        for x, n in zip(xs, ns):
            ax.text(x, -0.05, f"n={n}", ha="center", fontsize=7, color="gray")
        ax.axhline(0, color="k", lw=0.7, ls="--")
        ax.set_xticks(xs, labs)
        ax.set_ylabel("pred - target (distance units)")
        ax.set_xlabel(f"GT short side (px)\n{lab} error")
        ax.legend()
        ax.grid(alpha=0.3)
    fig.suptitle("V1  mode error trend by GT short side (error bars: 95% CI of the MEAN; "
                 "line: median)", fontsize=10)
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
    print(f"  w_err: med={metrics['werr']['median']:+.3f} sample_mean={metrics['sample_weighted_mean_werr']:+.3f} "
          f"bin_equal={bin_equal_w:+.3f} bin_median={bin_median_mean_w:+.3f}")
    print(f"  h_err: med={metrics['herr']['median']:+.3f} sample_mean={metrics['sample_weighted_mean_herr']:+.3f} "
          f"bin_equal={bin_equal_h:+.3f} bin_median={bin_median_mean_h:+.3f}")
    print(f"  classes={global_counts}")


if __name__ == "__main__":
    main()
