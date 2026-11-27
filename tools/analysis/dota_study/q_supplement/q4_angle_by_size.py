"""Q4: angle error vs object size (plan Q4, docs/engineering/20261121_1505).

Zero new inference: everything is computed from the existing unified val NPZ
(out/dota_study/l0_vis/l0_vis_val_full.npz, 56,181 rows / 2,998 patches).

Frozen protocol (see frozen_q_supplement.json):
  * size bins by GT short side (px on the 1024 canvas): <8, [8,12), [12,16),
    [16,24), [24,32), >=32;
  * aspect-ratio bins (raw GT w/h, >=1): [1,1.5), [1.5,2.5), >=2.5;
  * angle error: dtheta = wrap_pi(gt_theta - pred_theta), reported in degrees;
    two variants are computed because they answer different questions:
      - raw:  gt_box vs l0_box as stored (representation-level error, inflated
              for near-square boxes where (w,h,theta) == (h,w,theta+pi/2));
      - matched: GT representation picked by common.match_gt(ref=pre_box) so the
              comparison is geometric (same convention as the L0 diagnostics);
  * threshold 5 deg is frozen before running; a bin is called "angle
    untrustworthy" only if median |dtheta| >= 5 deg AND the conclusion survives
    AR stratification;
  * cluster bootstrap by original image id (patch[:5]), 2000 iters, seed
    20261119, 95% CI.

Outputs: out/dota_study/q_supplement/q4_angle_by_size.json
         out/dota_study/q_supplement/q4_angle_vs_size.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path("/mnt/d/cx/thired/deimv2_daod")
sys.path.insert(0, str(REPO / "tools/analysis/dota_study/l0_vis"))
from common import wrap_pi, match_gt, orig_ids  # noqa: E402

NPZ = REPO / "out/dota_study/l0_vis/l0_vis_val_full.npz"
OUT = REPO / "out/dota_study/q_supplement"
THRESH_DEG = 5.0
SIZE_EDGES = [0.0, 8.0, 12.0, 16.0, 24.0, 32.0, np.inf]
AR_EDGES = [1.0, 1.5, 2.5, np.inf]
BOOT, SEED, CI = 2000, 20261119, 0.95


def save_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=float),
                    encoding="utf-8")


def bin_idx(v: np.ndarray, edges) -> np.ndarray:
    return np.clip(np.searchsorted(edges, v, side="right") - 1, 0, len(edges) - 2)


def bin_labels(edges, suffix: str = "") -> list[str]:
    out = []
    for i in range(len(edges) - 1):
        a, b = float(edges[i]), float(edges[i + 1])
        if a == 0.0:
            out.append(f"<{b:g}{suffix}")
        elif np.isinf(b):
            out.append(f">={a:g}{suffix}")
        else:
            out.append(f"[{a:g},{b:g}){suffix}")
    return out


def cluster_bootstrap_median(x, groups, n_iter=BOOT, seed=SEED, ci=CI):
    """Bootstrap CI of the median, resampling whole original images."""
    ug = np.unique(groups)
    if len(ug) < 2:
        m = float(np.median(x))
        return m, m
    idx_by = {g: np.where(groups == g)[0] for g in ug}
    rng = np.random.default_rng(seed)
    meds = np.empty(n_iter, dtype=np.float64)
    for it in range(n_iter):
        pick = rng.choice(ug, size=len(ug), replace=True)
        sel = np.concatenate([idx_by[g] for g in pick])
        meds[it] = np.median(x[sel])
    lo, hi = np.percentile(meds, [(1 - ci) / 2 * 100, (1 + ci) / 2 * 100])
    return float(lo), float(hi)


def stats(mask: np.ndarray, dth: np.ndarray, groups) -> dict | None:
    """Median/p75/p90/mean |dtheta| (deg) + bootstrap CI + 5-deg exceedance."""
    m = np.asarray(mask, dtype=bool)
    if not m.any():
        return None
    a = np.abs(dth[m])
    med = float(np.median(a))
    lo, hi = cluster_bootstrap_median(a, groups[m])
    return {
        "n": int(m.sum()),
        "median_deg": float(np.degrees(med)),
        "median_rad": med,
        "median_ci_deg": [float(np.degrees(lo)), float(np.degrees(hi))],
        "mean_deg": float(np.degrees(a.mean())),
        "p75_deg": float(np.degrees(np.percentile(a, 75))),
        "p90_deg": float(np.degrees(np.percentile(a, 90))),
        "frac_gt_5deg": float((a > np.radians(THRESH_DEG)).mean()),
        "signed_median_deg": float(np.degrees(np.median(dth[m]))),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    z = np.load(NPZ, allow_pickle=True)
    short = np.asarray(z["short"], dtype=np.float64)
    gt = np.asarray(z["gt_box"], dtype=np.float64)
    pre = np.asarray(z["pre_box"], dtype=np.float64)
    l0 = np.asarray(z["l0_box"], dtype=np.float64)
    ie = np.asarray(z["ie"], dtype=np.float64)
    ip = np.asarray(z["ip"], dtype=np.float64)
    il = np.asarray(z["il"], dtype=np.float64)
    groups = orig_ids(z["patch"])
    n = len(short)

    # ---- angle errors -----------------------------------------------------
    dth_pre_raw = wrap_pi(gt[:, 4] - pre[:, 4])
    dth_l0_raw = wrap_pi(gt[:, 4] - l0[:, 4])
    gt_m, swapped = match_gt(pre, gt)
    dth_pre_m = wrap_pi(gt_m[:, 4] - pre[:, 4])
    dth_l0_m = wrap_pi(gt_m[:, 4] - l0[:, 4])

    w = gt[:, 2] * 1024.0
    h = gt[:, 3] * 1024.0
    ar = np.maximum(w, h) / np.maximum(np.minimum(w, h), 1e-9)

    sidx = bin_idx(short, SIZE_EDGES)
    aidx = bin_idx(ar, AR_EDGES)
    slab = bin_labels(SIZE_EDGES)
    alab = bin_labels(AR_EDGES)

    res: dict = {
        "npz": str(NPZ),
        "rows": int(n),
        "patches": int(len(np.unique(z["patch"]))),
        "frozen": {
            "size_edges_px": SIZE_EDGES,
            "ar_edges": AR_EDGES,
            "angle_threshold_deg": THRESH_DEG,
            "bootstrap": {"n_iter": BOOT, "seed": SEED, "ci": CI,
                          "cluster": "original image id (patch[:5])"},
        },
        "overall": {
            "pre_raw": stats(np.ones(n, bool), dth_pre_raw, groups),
            "l0_raw": stats(np.ones(n, bool), dth_l0_raw, groups),
            "pre_matched": stats(np.ones(n, bool), dth_pre_m, groups),
            "l0_matched": stats(np.ones(n, bool), dth_l0_m, groups),
            "frac_swapped_representation": float(swapped.mean()),
        },
        "by_size": {},
        "by_size_x_ar": {},
    }

    for i, lab in enumerate(slab):
        m = sidx == i
        res["by_size"][lab] = {
            "n": int(m.sum()),
            "frac": float(m.mean()),
            "pre_raw": stats(m, dth_pre_raw, groups),
            "l0_raw": stats(m, dth_l0_raw, groups),
            "pre_matched": stats(m, dth_pre_m, groups),
            "l0_matched": stats(m, dth_l0_m, groups),
        }
        res["by_size_x_ar"][lab] = {
            alab[j]: stats(m & (aidx == j), dth_l0_m, groups) for j in range(len(alab))
        }

    # L0 lost/kept reference values (for the figure annotation)
    c_enc = ie >= 0.5
    pre_cov = c_enc & (ip >= 0.5)
    lost = pre_cov & (il < 0.5)
    kept = pre_cov & (il >= 0.5)
    res["l0_lost_kept_matched"] = {
        "lost": stats(lost, dth_l0_m, groups),
        "kept": stats(kept, dth_l0_m, groups),
        "n_lost": int(lost.sum()),
        "n_kept": int(kept.sum()),
        "lost_frac": float(lost.sum() / max(pre_cov.sum(), 1)),
    }

    # threshold readout: first bin whose median |dtheta| >= 5 deg
    first_raw = next((lb for lb in slab
                      if (res["by_size"][lb]["l0_raw"] or {}).get("median_deg", 0) >= THRESH_DEG), None)
    first_m = next((lb for lb in slab
                    if (res["by_size"][lb]["l0_matched"] or {}).get("median_deg", 0) >= THRESH_DEG), None)
    # frozen decision rule (plan Q4 4.2): a size threshold only counts if the
    # median |dtheta| is >= 5 deg in a bin AND stays >= 5 deg for larger bins.
    med_seq = [res["by_size"][lb]["l0_matched"]["median_deg"] for lb in slab]
    sustained = None
    for i in range(len(slab)):
        if all(v >= THRESH_DEG for v in med_seq[i:]):
            sustained = slab[i]
            break
    ar_med = {al: [res["by_size_x_ar"][lb][al]["median_deg"]
                   for lb in slab if res["by_size_x_ar"][lb][al] is not None] for al in alab}
    if sustained is not None:
        verdict = f"angle untrustworthy from {sustained} (sustained median >= {THRESH_DEG:g} deg)"
    else:
        verdict = ("no size threshold: matched median |dtheta| stays below "
                   f"{THRESH_DEG:g} deg at every size bin -> angle error is not "
                   "size-driven; do NOT open P2 on this criterion")
    res["readout"] = {
        "first_bin_median_ge_5deg_raw": first_raw,
        "first_bin_median_ge_5deg_matched": first_m,
        "sustained_ge_5deg_from": sustained,
        "verdict": verdict,
        "matched_median_deg_by_size": dict(zip(slab, med_seq)),
        "matched_median_deg_by_ar": ar_med,
        "note": "raw variant is representation-level (near-square ambiguity); "
                "matched variant is geometric and is the one that decides P2 entry",
    }

    save_json(OUT / "q4_angle_by_size.json", res)
    # ---- figure -----------------------------------------------------------
    x = np.arange(len(slab))

    def series(key: str, field: str = "median_deg"):
        ys, lo, hi = [], [], []
        for lb in slab:
            s = res["by_size"][lb][key]
            ys.append(s[field])
            lo.append(s["median_ci_deg"][0])
            hi.append(s["median_ci_deg"][1])
        return np.array(ys), np.array(lo), np.array(hi)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    ax = axes[0]
    for key, style, lab in (
        ("l0_matched", dict(color="tab:blue", marker="s"), "L0 vs GT (matched, geometric)"),
        ("pre_matched", dict(color="tab:gray", marker="^", ls="--"), "pre vs GT (matched)"),
    ):
        y, lo, hi = series(key)
        ax.errorbar(x, y, yerr=[np.clip(y - lo, 0, None), np.clip(hi - y, 0, None)],
                    capsize=3, label=lab, **style)
    ax.axhline(THRESH_DEG, color="k", ls=":", lw=1)
    ax.text(len(slab) - 1.05, THRESH_DEG + 0.15, "5 deg threshold", fontsize=8, ha="right")
    ax.set_xticks(x)
    ax.set_xticklabels(slab, rotation=20)
    ax.set_xlabel("GT short side (px, 1024 canvas)")
    ax.set_ylabel("median |angle error| (deg)")
    ax.set_title("Q4a: geometric angle error vs size (median, 95% CI)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1]
    for key, style, lab in (
        ("l0_raw", dict(color="tab:red", marker="o"), "L0 vs GT (raw representation)"),
        ("l0_matched", dict(color="tab:blue", marker="s"), "L0 vs GT (matched, geometric)"),
    ):
        y, lo, hi = series(key)
        ax.errorbar(x, y, yerr=[np.clip(y - lo, 0, None), np.clip(hi - y, 0, None)],
                    capsize=3, label=lab, **style)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(slab, rotation=20)
    ax.set_xlabel("GT short side (px, 1024 canvas)")
    ax.set_ylabel("median |angle error| (deg, log scale)")
    ax.set_title("Q4b: raw (bimodal, ambiguity) vs matched (geometric)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which="both")

    ax = axes[2]
    colors = ["tab:green", "tab:orange", "tab:purple"]
    for j, (al, c) in enumerate(zip(alab, colors)):
        ys = []
        for lb in slab:
            s = res["by_size_x_ar"][lb][al]
            ys.append(np.nan if s is None else s["median_deg"])
        ax.plot(x, ys, marker="o", color=c, label=f"AR {al}")
    ax.axhline(THRESH_DEG, color="k", ls=":", lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels(slab, rotation=20)
    ax.set_xlabel("GT short side (px, 1024 canvas)")
    ax.set_ylabel("median |L0 angle error| (deg, matched)")
    ax.set_title("Q4c: geometric angle error, stratified by aspect ratio")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(OUT / "q4_angle_vs_size.png", dpi=150)
    plt.close(fig)

    # ---- console summary --------------------------------------------------
    print("=== Q4 angle error vs size ===")
    print(f"rows={n} patches={res['patches']} swapped_rep={res['overall']['frac_swapped_representation']:.3f}")
    hdr = f"{'bin':12s} {'n':>7s} {'raw_med':>8s} {'raw_CI':>16s} {'match_med':>10s} {'match_CI':>16s} {'>5deg':>7s}"
    print(hdr)
    for lb in slab:
        r = res["by_size"][lb]
        raw, mat = r["l0_raw"], r["l0_matched"]
        print(f"{lb:12s} {raw['n']:7d} {raw['median_deg']:8.3f} "
              f"[{raw['median_ci_deg'][0]:6.3f},{raw['median_ci_deg'][1]:6.3f}] "
              f"{mat['median_deg']:10.3f} "
              f"[{mat['median_ci_deg'][0]:6.3f},{mat['median_ci_deg'][1]:6.3f}] "
              f"{mat['frac_gt_5deg'] * 100:6.1f}%")
    print("\nreadout:", json.dumps(res["readout"], ensure_ascii=False))
    lk = res["l0_lost_kept_matched"]
    print(f"L0 lost/kept (matched dtheta median): lost={lk['lost']['median_deg']:.3f} deg "
          f"(n={lk['n_lost']}), kept={lk['kept']['median_deg']:.3f} deg (n={lk['n_kept']})")
    print("wrote", OUT / "q4_angle_by_size.json")
    print("wrote", OUT / "q4_angle_vs_size.png")


if __name__ == "__main__":
    main()
