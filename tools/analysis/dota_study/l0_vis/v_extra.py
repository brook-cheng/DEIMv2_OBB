"""Supplementary figures/stats required by plan v1.3 that the main scripts
did not emit:

V1: per-class error trends; V2: fig3 (probe err vs head0 err), fig4 (grouped
errors), fig5 (target distributions); V5: per-group (size/aspect/class) delta
tables to verify "not driven by a single group" (plan 6.5 step 4); C01: swapped-
row fgl-vs-diagnostic target gap stats.

Outputs: v1_extra.json, v2_extra.json, v5_groups.json, c01_swapped_stats.json,
v1_trends_by_class.png, v2_error_vs_head0.png, v2_grouped_errors.png,
v2_target_distributions.png, v5_group_deltas.png, v5_iou.npz
"""
from __future__ import annotations

import json
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.linear_model import Ridge  # noqa: E402

from common import (  # noqa: E402
    load_frozen_config, load_train, load_val_unified, make_sets, match_gt,
    mode_targets, fgl_mode_targets, modes_from_4_np, gt_geometry, to_quads,
    poly_iou, orig_ids, save_json, OUT_DIR, load_model_heads,
    cluster_bootstrap_mean,
)
from engine.deim.dfine_utils import distance2bbox_obb  # noqa: E402

SEED = 20261119


def bin_idx(values, edges):
    return np.clip(np.searchsorted(edges, values, side="right") - 1,
                   0, len(edges) - 2)


def group_mask(b, i, lab):
    """b: integer bin codes (compare to i) or label array (compare to lab)."""
    return (b == i) if b.dtype.kind in "iu" else (b == lab)


def bin_labels(edges):
    out = []
    for i in range(len(edges) - 1):
        a, b = edges[i], edges[i + 1]
        out.append(f">={int(a)}" if np.isinf(b) else f"[{int(a)},{int(b)})")
    return out


def main():
    cfg = load_frozen_config()
    v1c, v2c = cfg["v1"], cfg["v2"]
    tr, va = load_train(), load_val_unified()
    trs, vas = make_sets(tr), make_sets(va)
    mva, mtr = vas["pre"], trs["pre"]

    pre, gt = va["pre_box"], va["gt_box"]
    gtm, swap = match_gt(pre, gt)
    tw, th = mode_targets(pre, gtm)
    pw, ph = modes_from_4_np(va["distance"][:, :4])
    ew, eh = pw - tw, ph - th
    short, aspect = gt_geometry(gtm)
    cls = np.asarray(va["cls"])
    groups = orig_ids(va["patch"])

    # pre-covered-space copies (the space the probe is fit/evaluated on)
    t_w, t_h = tw[mva], th[mva]
    e_w, e_h = ew[mva], eh[mva]
    cls_p = cls[mva]
    sb_p = bin_idx(short[mva], v1c["short_bins_px"])
    ab_p = bin_idx(aspect[mva], v1c["aspect_bins"])
    gva = groups[mva]
    lost_p = vas["lost"][mva]
    kept_p = vas["kept"][mva]
    Np = int(mva.sum())

    # ---------- V1 per-class trends ----------
    s_edges = v1c["short_bins_px"]
    s_lab = bin_labels(s_edges)
    sb = bin_idx(short, s_edges)
    min_n = v1c["min_bin_n"]
    v1x = {"per_class_short_trend": {}, "class_note": f"classes with >=200 pre-covered rows; min_bin_n={min_n}"}
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    for ax, (name, err) in zip(axes, (("w_err", ew), ("h_err", eh))):
        for ci, c in enumerate(sorted(set(cls[mva]))):
            cm = mva & (cls == c)
            if cm.sum() < 200:
                continue
            xs, ys = [], []
            for i, lab in enumerate(s_lab):
                m = cm & (sb == i)
                if m.sum() >= min_n:
                    xs.append(i)
                    ys.append(float(np.median(err[m])))
            if len(xs) >= 2:
                ax.plot(xs, ys, "o-", ms=3, color=colors[ci % 10],
                        label=f"{c} (n={int(cm.sum())})", alpha=0.85)
                v1x["per_class_short_trend"].setdefault(name, {})[c] = {
                    s_lab[x]: float(y) for x, y in zip(xs, ys)}
        ax.axhline(0, color="k", ls="--", lw=0.7)
        ax.set_xticks(range(len(s_lab)), s_lab, fontsize=8)
        ax.set_xlabel("GT short side (px)")
        ax.set_ylabel("median (pred - target)")
        ax.set_title(f"V1  {name} by class and GT short side")
        ax.legend(fontsize=6, ncol=2)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "v1_trends_by_class.png", dpi=150)
    plt.close(fig)
    save_json(v1x, "v1_extra.json")

    # ---------- V2 probe refit with frozen alpha ----------
    v2m = json.loads((OUT_DIR / "v2_metrics.json").read_text(encoding="utf-8"))
    Xtr, Xva = tr["head_in"][mtr], va["head_in"][mva]
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd[sd < 1e-8] = 1.0
    Xtr_s, Xva_s = (Xtr - mu) / sd, (Xva - mu) / sd
    gtrm, _ = match_gt(tr["pre_box"][mtr], tr["gt_box"][mtr])
    tw_tr, th_tr = mode_targets(tr["pre_box"][mtr], gtrm)

    v2x = {"per_row": {}, "grouped": {}}
    probe_preds = {}
    for dim, ttr, tvap, herrp in (("mode_w", tw_tr, t_w, e_w), ("mode_h", th_tr, t_h, e_h)):
        a = v2m[dim]["alpha_selected"]
        pr = Ridge(alpha=a, fit_intercept=True).fit(Xtr_s, ttr)
        pred = pr.predict(Xva_s)
        probe_preds[dim] = pred
        probe_err = np.abs(pred - tvap)
        v2x["per_row"][dim] = {
            "n": Np,
            "mae_probe": float(probe_err.mean()),
            "mae_head0": float(np.abs(herrp).mean()),
            "median_abs_probe_err": float(np.median(probe_err)),
            "median_abs_head0_err": float(np.median(np.abs(herrp))),
            "spearman_abs_probe_vs_abs_head0": float(
                np.corrcoef(np.argsort(np.argsort(probe_err)),
                            np.argsort(np.argsort(np.abs(herrp))))[0, 1]),
        }

    # fig3: probe err vs head0 err (subsampled scatter)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    rng = np.random.default_rng(SEED)
    sub = rng.choice(Np, size=8000, replace=False)
    for ax, (dim, herrp, tvap) in zip(axes, (("mode_w", e_w, t_w), ("mode_h", e_h, t_h))):
        pe = np.abs(probe_preds[dim] - tvap)[sub]
        he = np.abs(herrp)[sub]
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

    # fig4: grouped MAE (short / aspect / class), probe vs median baseline
    a_edges = v1c["aspect_bins"]
    a_lab = bin_labels(a_edges)
    ab_p_full = ab_p  # pre-space aspect bins computed earlier
    med_vals = {d: float(np.median(t)) for d, t in
                (("mode_w", tw_tr), ("mode_h", th_tr))}

    def grouped_mae(dim, mask_vals, tvap):
        pred = probe_preds[dim]
        base = np.full(Np, med_vals[dim])
        return (float(np.abs(pred[mask_vals] - tvap[mask_vals]).mean()),
                float(np.abs(base[mask_vals] - tvap[mask_vals]).mean()))

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for ax, (name, b, labs, tvap) in zip(axes, (
            ("short side", sb_p, s_lab, None),
            ("aspect", ab_p_full, a_lab, None),
            ("class", cls_p, sorted(set(cls_p)), None))):
        xs, prow, pbase, ns = [], [], [], []
        for i, lab in enumerate(labs):
            m = group_mask(b, i, lab)
            n = int(np.asarray(m).sum())
            if n < min_n:
                continue
            probe_w, base_w = grouped_mae("mode_w", m, t_w)
            probe_h, base_h = grouped_mae("mode_h", m, t_h)
            xs.append(lab)
            prow.append((probe_w + probe_h) / 2)
            pbase.append((base_w + base_h) / 2)
            ns.append(n)
            v2x["grouped"].setdefault(name, {})[str(lab)] = {
                "n": n, "mae_probe_w": probe_w, "mae_median_w": base_w,
                "mae_probe_h": probe_h, "mae_median_h": base_h}
        xx = np.arange(len(xs))
        ax.bar(xx - 0.2, pbase, 0.4, label="median baseline", color="gray", alpha=0.7)
        ax.bar(xx + 0.2, prow, 0.4, label="probe", color="tab:blue", alpha=0.8)
        ax.set_xticks(xx, xs, rotation=45, ha="right", fontsize=7)
        ax.set_ylabel("mean MAE (w,h)")
        ax.set_title(f"V2  grouped error: {name}")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "v2_grouped_errors.png", dpi=150)
    plt.close(fig)

    # fig5: target distributions (pre-covered space)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, (dim, tvap) in zip(axes, (("mode_w", t_w), ("mode_h", t_h))):
        for gname, gm, color in (("lost", lost_p, "tab:red"),
                                 ("kept", kept_p, "tab:green")):
            ax.hist(tvap[gm], bins=60, alpha=0.5, label=gname, color=color, density=True)
        ax.axvline(np.median(tvap), color="k", ls="--", lw=0.8)
        ax.set_xlabel(f"diagnostic target {dim}")
        ax.set_ylabel("density")
        ax.set_title(f"V2  target distribution {dim}")
        ax.legend()
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "v2_target_distributions.png", dpi=150)
    plt.close(fig)
    save_json(v2x, "v2_extra.json")

    # ---------- C01 swapped-row stats ----------
    sw = swap[mva]
    twf, thf = fgl_mode_targets(pre, gt)
    dw = np.abs(t_w - twf[mva])[sw]
    dh = np.abs(t_h - thf[mva])[sw]
    c01 = {
        "swap_rate_pre_covered": float(sw.mean()),
        "n_swapped": int(sw.sum()),
        "median_abs_dmode_w_swapped": float(np.median(dw)),
        "p90_abs_dmode_w_swapped": float(np.percentile(dw, 90)),
        "max_abs_dmode_w_swapped": float(dw.max()),
        "median_abs_dmode_h_swapped": float(np.median(dh)),
        "p90_abs_dmode_h_swapped": float(np.percentile(dh, 90)),
        "note": "fgl target uses raw GT rep; diagnostic uses matched rep (plan 1.6)",
    }
    save_json(c01, "c01_swapped_stats.json")

    # ---------- V5 per-group deltas ----------
    v5m = json.loads((OUT_DIR / "v5_metrics.json").read_text(encoding="utf-8"))
    fp = v5m["fitted_params"]
    sigma = fp["sigma"]
    head0, project, reg_scale = load_model_heads(device="cuda:0")
    h = va["head_in"][mva].astype(np.float32)
    pre_p, gt_p = pre[mva], gt[mva]
    deta = va["distance"][mva][:, 4]
    iou_l0 = va["il"][mva]
    iou_pre = va["ip"][mva]
    lost_m = vas["lost"][np.where(mva)[0]]
    kept_m = vas["kept"][np.where(mva)[0]]
    fallback = np.where(lost_m, iou_pre, iou_l0)
    gva = groups[mva]

    W = head0.layers[-1].weight.detach().cpu().numpy().reshape(4, 33, 256)
    u_rw = W[0].mean(0) + W[2].mean(0)
    u_rw /= np.linalg.norm(u_rw)
    u_rh = W[1].mean(0) + W[3].mean(0)
    u_rh /= np.linalg.norm(u_rh)
    topk = np.array(fp["i3_channels"])

    def decode(hp):
        x = torch.tensor(hp, dtype=torch.float32, device="cuda:0")
        with torch.no_grad():
            logits = head0(x).reshape(-1, 4, 33)
            d4 = (torch.softmax(logits, -1) @ project).cpu().numpy()
        d5 = np.concatenate([d4, deta[:, None]], axis=1)
        box = distance2bbox_obb(torch.tensor(pre_p, dtype=torch.float32),
                                torch.tensor(d5, dtype=torch.float32), reg_scale).numpy()
        q1, q2 = to_quads(box), to_quads(gt_p)
        return np.array([poly_iou(q1[i], q2[i]) for i in range(len(q1))])

    hnorm = np.linalg.norm(h, axis=1, keepdims=True)
    hnorm[hnorm < 1e-9] = 1.0
    h3 = h.copy()
    h3[:, topk] = 0.0
    ious = {
        "I1_readout_shift": decode(h + fp["a_w_sigma"] * sigma * u_rw
                                   + fp["a_h_sigma"] * sigma * u_rh),
        "I2_l2_normalize": decode(h * (fp["i2_norm"] / hnorm)),
        "I3_zero_topk16": decode(h3),
    }
    np.savez_compressed(OUT_DIR / "v5_iou.npz", iou_l0=iou_l0, iou_pre=iou_pre,
                        fallback=fallback, **{k: v for k, v in ious.items()})

    vg = {"baselines": {"L0@0.5": float((iou_l0 >= 0.5).mean()),
                        "L0@0.75": float((iou_l0 >= 0.75).mean())},
          "interventions": {}}
    for name, iou in ious.items():
        vg["interventions"][name] = {}
        for gname, b, labs in (("short", sb_p, s_lab),
                               ("aspect", ab_p_full, a_lab),
                               ("class", cls_p, sorted(set(cls_p)))):
            rows = {}
            for i, lab in enumerate(labs):
                m = group_mask(b, i, lab)
                n = int(np.asarray(m).sum())
                if n < min_n:
                    continue
                d05 = float((iou[m] >= 0.5).mean() - (iou_l0[m] >= 0.5).mean()) * 100
                d75f = None
                if lost_m[m].any():
                    d75f = float((iou[m][lost_m[m]] >= 0.75).mean()
                                 - (fallback[m][lost_m[m]] >= 0.75).mean()) * 100
                rows[str(lab)] = {"n": n, "d_cov05_pp": d05,
                                  "d_cov075_lost_pp": d75f}
            vg["interventions"][name][gname] = rows
        # step4 proper: single-group contribution to positive overall cov mass
        d_overall = (iou >= 0.5).astype(float) - (iou_l0 >= 0.5).astype(float)
        pos = d_overall > 0
        shares = {}
        if pos.any():
            for gname, b, labs in (("short", sb_p, s_lab),
                                   ("class", cls_p, sorted(set(cls_p)))):
                tot = 0.0
                sh = {}
                for i, lab in enumerate(labs):
                    m = group_mask(b, i, lab) & pos
                    sh[str(lab)] = float(d_overall[m].sum())
                    tot += sh[str(lab)]
                if tot > 0:
                    shares[gname] = {k: v / tot for k, v in sh.items()}
        vg["interventions"][name]["positive_mass_share"] = shares
        vg["interventions"][name]["max_single_group_share"] = (
            max(max(v.values()) for v in shares.values()) if shares else None)
    save_json(vg, "v5_groups.json")

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    for ax, gname, b, labs in (
            (axes[0], "short", sb_p, s_lab),
            (axes[1], "class", cls_p, sorted(set(cls_p)))):
        xs = [lab for i, lab in enumerate(labs)
              if np.asarray(group_mask(b, i, lab)).sum() >= min_n]
        xx = np.arange(len(xs))
        for j, name in enumerate(ious):
            vals = [vg["interventions"][name][gname][l]["d_cov05_pp"] for l in xs]
            ax.bar(xx + (j - 1) * 0.25, vals, 0.25, label=name)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(xx, xs, rotation=45, ha="right", fontsize=7)
        ax.set_ylabel("dcoverage@0.5 vs L0 (pp)")
        ax.set_title(f"V5  per-{gname} delta")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "v5_group_deltas.png", dpi=150)
    plt.close(fig)

    print("extra done")
    print("C01 swapped:", json.dumps(c01, indent=1))
    for name in ious:
        print(name, "max single group share:",
              round(vg["interventions"][name]["max_single_group_share"] or 0, 3))


if __name__ == "__main__":
    main()
