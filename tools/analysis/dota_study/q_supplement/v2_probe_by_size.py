"""V2 probe re-binned into the Q1 six size bins (analysis only, no training).

Reuses the EXACT frozen V2 setup from tools/analysis/dota_study/l0_vis/v2_probe.py
and frozen_config.json 'v2':
  * feature: head_in (256), standardized with TRAIN mean/std (fitted once, not per bin)
  * target: mode_w*, mode_h* = S*(GT_matched/pre - 1), matched representation
  * probe: Ridge(alpha chosen by V2's grouped 5-fold CV on train; NOT re-tuned),
            fitted on all train pre-covered rows
  * baseline: train median of the target (V2's best trivial baseline for both dims)
  * paired delta = |probe_err| - |base_err| per row
  * cluster bootstrap by original image id (patch[:5]), 2000 iters, seed 20261119, 95% CI

WHAT CHANGES vs V2: only the EVALUATION grouping. V2 reported groups at
[0,16)/[16,32)/... using v1 short_bins; this script reports at the Q1 six bins
<8/[8,12)/[12,16)/[16,24)/[24,32)/>=32, computed from short = min edge length
of the matched GT quad (same source as l0_vis NPZ 'short', see collect_attn.py:88).
No coefficient, alpha, or baseline is refitted per bin, so this is not tuning.

Outputs: out/dota_study/q_supplement/v2_probe_by_size.json
         out/dota_study/q_supplement/v2_probe_by_size.png
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.linear_model import Ridge  # noqa: E402

REPO = Path("/mnt/d/cx/thired/deimv2_daod")
sys.path.insert(0, str(REPO / "tools/analysis/dota_study/l0_vis"))
from common import (  # noqa: E402
    load_frozen_config, load_train, load_val_unified, make_sets,
    match_gt, mode_targets, cluster_bootstrap_mean, orig_ids,
)

OUT = REPO / "out/dota_study/q_supplement"
SEED = 20261119
SIZE_EDGES = [0.0, 8.0, 12.0, 16.0, 24.0, 32.0, np.inf]


def save_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=float),
                    encoding="utf-8")


def bin_idx(v, edges):
    return np.clip(np.searchsorted(edges, v, side="right") - 1, 0, len(edges) - 2)


def bin_labels(edges):
    out = []
    for i in range(len(edges) - 1):
        a, b = float(edges[i]), float(edges[i + 1])
        if a == 0.0:
            out.append(f"<{b:g}")
        elif math.isinf(b):
            out.append(f">={a:g}")
        else:
            out.append(f"[{a:g},{b:g})")
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = load_frozen_config()
    v2c = cfg["v2"]

    tr = load_train()
    va = load_val_unified()
    trs, vas = make_sets(tr), make_sets(va)
    mtr, mva = trs["pre"], vas["pre"]

    Xtr = np.asarray(tr["head_in"][mtr], dtype=np.float64)
    Xva = np.asarray(va["head_in"][mva], dtype=np.float64)
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd[sd < 1e-8] = 1.0
    Xtr_s, Xva_s = (Xtr - mu) / sd, (Xva - mu) / sd

    def targets(z, m):
        pre, gt = z["pre_box"][m], z["gt_box"][m]
        gtm, _ = match_gt(pre, gt)
        return mode_targets(pre, gtm)

    tw_tr, th_tr = targets(tr, mtr)
    tw_va, th_va = targets(va, mva)
    gva = orig_ids(np.asarray(va["patch"])[mva])

    # GT short side of the MATCHED representation (same as V2's gt_geometry(gt_m))
    gtm_va, _ = match_gt(va["pre_box"][mva], va["gt_box"][mva])
    w = gtm_va[:, 2] * 1024.0
    h = gtm_va[:, 3] * 1024.0
    short = np.minimum(w, h)
    sidx = bin_idx(short, SIZE_EDGES)
    slab = bin_labels(SIZE_EDGES)

    res = {
        "note": ("V2 probe re-binned to Q1 six size bins. Probe/alpha/baseline are the "
                 "FROZEN V2 setup (no refit per bin); only the evaluation grouping changed."),
        "row_set": "val pre-covered (ie>=0.5 & ip>=0.5)",
        "n_rows": int(mva.sum()),
        "size_edges_px": SIZE_EDGES,
        "bootstrap": {"n_iter": v2c["bootstrap"]["n_iter"], "seed": v2c["bootstrap"]["seed"],
                      "ci": v2c["bootstrap"]["ci"], "cluster": "original image id (patch[:5])"},
        "baseline": "train median of target (V2 best trivial baseline)",
        "dims": {},
    }

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, (dim, ttr, tva) in zip(axes, (("mode_w", tw_tr, tw_va), ("mode_h", th_tr, th_va))):
        # frozen alpha from V2 result (do NOT re-tune)
        alpha = float(json.loads((REPO / "out/dota_study/l0_vis/v2_metrics.json").read_text())[dim]["alpha_selected"])
        probe = Ridge(alpha=alpha, fit_intercept=True).fit(Xtr_s, ttr)
        pred_probe = probe.predict(Xva_s)
        med_tr = float(np.median(ttr))
        pred_base = np.full(len(tva), med_tr)

        err_probe = np.abs(pred_probe - tva)
        err_base = np.abs(pred_base - tva)
        delta = err_probe - err_base   # negative = probe better than median baseline

        dr = {"alpha": alpha, "train_median": med_tr,
              "overall": {
                  "n": int(len(tva)),
                  "mae_probe": float(err_probe.mean()),
                  "mae_baseline": float(err_base.mean()),
                  "rel_improvement": float(1.0 - err_probe.mean() / err_base.mean()),
                  "delta_mean": float(delta.mean()),
              },
              "by_size": {}}
        for i, lab in enumerate(slab):
            m = sidx == i
            if not m.any():
                dr["by_size"][lab] = None
                continue
            est, lo, hi, _ = cluster_bootstrap_mean(delta[m], gva[m],
                                                    n_iter=v2c["bootstrap"]["n_iter"],
                                                    seed=v2c["bootstrap"]["seed"],
                                                    ci=v2c["bootstrap"]["ci"])
            pw, pb = float(err_probe[m].mean()), float(err_base[m].mean())
            dr["by_size"][lab] = {
                "n": int(m.sum()),
                "mae_probe": pw,
                "mae_baseline": pb,
                "rel_improvement": float(1.0 - pw / pb),
                "delta_mean": float(delta[m].mean()),
                "delta_ci": [float(lo), float(hi)],
                "probe_beats_baseline_ci": bool(hi < 0),
                "median_short_px": float(np.median(short[m])),
            }
        res["dims"][dim] = dr

        x = np.arange(len(slab))
        ys = []
        los, his = [], []
        for lab in slab:
            d = dr["by_size"][lab]
            if d is None:
                ys.append(np.nan); los.append(np.nan); his.append(np.nan)
            else:
                ys.append(d["delta_mean"]); los.append(d["delta_ci"][0]); his.append(d["delta_ci"][1])
        ys = np.array(ys)
        ax.errorbar(x, ys, yerr=[np.clip(ys - los, 0, None), np.clip(his - ys, 0, None)],
                    capsize=3, marker="o", color="tab:blue" if dim == "mode_w" else "tab:red",
                    label="Δ = |probe err| - |median err|")
        ax.axhline(0, color="k", lw=1)
        ax.set_xticks(x); ax.set_xticklabels(slab, rotation=20)
        ax.set_xlabel("GT short side (px)")
        ax.set_ylabel("paired MAE difference")
        ax.set_title(f"V2 probe vs median baseline — {dim}\n(negative = probe better; 95% CI)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(OUT / "v2_probe_by_size.png", dpi=150)
    plt.close(fig)

    save_json(OUT / "v2_probe_by_size.json", res)

    print("=== V2 probe re-binned (Q1 six bins) ===")
    print(f"rows={res['n_rows']}")
    for dim in ("mode_w", "mode_h"):
        dr = res["dims"][dim]
        ov = dr["overall"]
        print(f"\n[{dim}] alpha={dr['alpha']:g} median_base={dr['train_median']:+.4f} "
              f"overall MAE probe={ov['mae_probe']:.4f} base={ov['mae_baseline']:.4f} "
              f"rel={ov['rel_improvement'] * 100:.2f}%")
        print(f"{'bin':10s} {'n':>7s} {'MAE_p':>8s} {'MAE_b':>8s} {'rel%':>7s} {'Δmean':>8s} {'ΔCI':>18s} {'p<b':>5s}")
        for lab in slab:
            d = dr["by_size"][lab]
            if d is None:
                print(f"  {lab:10s} empty"); continue
            print(f"{lab:10s} {d['n']:7d} {d['mae_probe']:8.4f} {d['mae_baseline']:8.4f} "
                  f"{d['rel_improvement'] * 100:6.2f}% {d['delta_mean']:+8.4f} "
                  f"[{d['delta_ci'][0]:+.4f},{d['delta_ci'][1]:+.4f}] "
                  f"{str(d['probe_beats_baseline_ci']):>5s}")
    print("\nwrote", OUT / "v2_probe_by_size.json")
    print("wrote", OUT / "v2_probe_by_size.png")


if __name__ == "__main__":
    main()
