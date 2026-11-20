"""Plan-question answers: fill the small gaps between plan v1.3 and the
accepted execution report, using ONLY existing artifacts (no inference, no
training).

Addresses:
  * V2 plan 3.2/3.3: lost/kept grouped probe performance, R^2 and Spearman
    (computed from v2_deltas.npz, the audit artifact of the accepted V2 run);
  * V1 plan 2.5: explicit "distribution overlap" / between-bin effect sizes for
    the adjacent short-side bins (from the unified val NPZ);
  * V5 plan 6.4: per-sample IoU gain/loss and the explicit "is it merely back to
    pre?" comparison (from v5_iou.npz + the unified val NPZ);
  * V3 plan 4.4: feature-norm change along the preset directions (path
    explanation only; data-derived directions, no model load).

Outputs: plan_question_answers.json
"""
from __future__ import annotations

import json

import numpy as np

from common import (
    OUT_DIR, cluster_bootstrap_mean, load_frozen_config, load_train,
    load_val_unified, make_sets, match_gt, mode_targets, gt_geometry, orig_ids,
)


def ecdf_overlap(a, b, n_bins=100):
    lo = min(np.min(a), np.min(b))
    hi = max(np.max(a), np.max(b))
    edges = np.linspace(lo, hi, n_bins + 1)
    ha, _ = np.histogram(a, bins=edges)
    hb, _ = np.histogram(b, bins=edges)
    ha = ha / max(ha.sum(), 1)
    hb = hb / max(hb.sum(), 1)
    return float(np.minimum(ha, hb).sum())


def main():
    va = load_val_unified()
    sets = make_sets(va)
    pre, lost, kept = sets["pre"], sets["lost"], sets["kept"]
    idx = np.where(pre)[0]
    n_pre = int(pre.sum())

    gtm, _ = match_gt(va["pre_box"], va["gt_box"])
    short, _ = gt_geometry(gtm)
    cls = np.asarray(va["cls"])
    il, ip = va["il"].astype(np.float64), va["ip"].astype(np.float64)

    out = {"meta": {
        "script": "tools/analysis/dota_study/l0_vis/plan_question_answers.py",
        "basis": "unified val NPZ + v2_deltas.npz + v5_iou.npz (existing accepted artifacts)",
        "no_new_inference": True, "no_training": True,
        "purpose": "explicit answers for plan v1.3 questions/criteria that the "
                   "execution report did not spell out",
    }}

    # ---------------------------------------------------------------- V2 gap
    dz = np.load(OUT_DIR / "v2_deltas.npz")
    row_idx = dz["row_idx"].astype(np.int64)
    assert np.array_equal(row_idx, idx), "v2_deltas row mapping mismatch"
    lost_v2 = lost[idx]
    kept_v2 = kept[idx]
    groups_v2 = orig_ids(va["patch"])[idx]
    v2 = {}
    for dim in ("w", "h"):
        pred = dz[f"probe_pred_{dim}"].astype(np.float64)
        base = dz[f"base_pred_{dim}"].astype(np.float64)
        tgt = dz[f"target_{dim}"].astype(np.float64)
        d = {
            "mae_probe_overall": float(np.mean(np.abs(pred - tgt))),
            "mae_base_overall": float(np.mean(np.abs(base - tgt))),
            "mae_probe_lost": float(np.mean(np.abs(pred - tgt)[lost_v2])),
            "mae_base_lost": float(np.mean(np.abs(base - tgt)[lost_v2])),
            "mae_probe_kept": float(np.mean(np.abs(pred - tgt)[kept_v2])),
            "mae_base_kept": float(np.mean(np.abs(base - tgt)[kept_v2])),
            "r2_probe_overall": float(1 - np.sum((pred - tgt) ** 2) / np.sum((tgt - tgt.mean()) ** 2)),
            "spearman_probe_vs_target": float(np.corrcoef(
                np.argsort(np.argsort(pred)), np.argsort(np.argsort(tgt)))[0, 1]),
        }
        delta = np.abs(pred - tgt) - np.abs(base - tgt)
        for gname, gm in (("all", np.ones(len(tgt), bool)), ("lost", lost_v2), ("kept", kept_v2)):
            est, lo, hi, _ = cluster_bootstrap_mean(delta[gm], groups_v2[gm],
                                                   n_iter=2000, seed=20261119)
            d[f"paired_delta_{gname}"] = {"mean": float(est), "ci_lo": float(lo),
                                          "ci_hi": float(hi)}
        v2["mode_w" if dim == "w" else "mode_h"] = d
    out["v2_lost_kept_and_aux_metrics"] = v2

    # ---------------------------------------------------------------- V1 gap
    cfg = load_frozen_config()
    edges = np.asarray(cfg["v1"]["short_bins_px"], dtype=np.float64)
    sb = np.clip(np.searchsorted(edges, short, side="right") - 1, 0, len(edges) - 2)
    tw, th = mode_targets(va["pre_box"], gtm)
    ew = (va["distance"][:, 0] + va["distance"][:, 2]) - tw
    eh = (va["distance"][:, 1] + va["distance"][:, 3]) - th
    labels = [f">={int(edges[i])}" if edges[i + 1] > 1e8 else f"[{int(edges[i])},{int(edges[i+1])})"
              for i in range(len(edges) - 1)]
    overlaps = []
    for i in range(len(labels) - 1):
        ma = pre & (sb == i)
        mb = pre & (sb == i + 1)
        rec = {"pair": f"{labels[i]} vs {labels[i+1]}", "n_a": int(ma.sum()), "n_b": int(mb.sum())}
        for name, arr in (("w_err", ew), ("h_err", eh)):
            a, b = arr[ma], arr[mb]
            pooled = np.sqrt((a.var() + b.var()) / 2 + 1e-12)
            rec[name] = {
                "mean_a": float(a.mean()), "mean_b": float(b.mean()),
                "effect_size_d": float((a.mean() - b.mean()) / pooled),
                "overlap_coefficient": ecdf_overlap(a, b),
            }
        overlaps.append(rec)
    out["v1_adjacent_bin_separation"] = {
        "criterion_note": "plan 2.5 success branch needs 'distribution not overlapping'; "
                          "overlap coefficient here is the histogram-intersection of adjacent "
                          "size-bin error distributions (1 = identical, 0 = disjoint)",
        "pairs": overlaps,
    }

    # ---------------------------------------------------------------- V5 gap
    v5z = np.load(OUT_DIR / "v5_iou.npz")
    iou_l0 = v5z["iou_l0"].astype(np.float64)
    fallback = v5z["fallback"].astype(np.float64)
    lost_m = lost[idx]
    kept_m = kept[idx]
    pre_iou = ip[idx]
    v5 = {}
    for name in ("I1_readout_shift", "I2_l2_normalize", "I3_zero_topk16"):
        iou = v5z[name].astype(np.float64)
        d_l0 = iou - iou_l0
        d_fb = iou[lost_m] - fallback[lost_m]
        v5[name] = {
            "vs_L0_all": {
                "mean_d_iou": float(d_l0.mean()),
                "median_d_iou": float(np.median(d_l0)),
                "n_improved": int((d_l0 > 1e-12).sum()),
                "n_worsened": int((d_l0 < -1e-12).sum()),
                "n_unchanged": int((np.abs(d_l0) <= 1e-12).sum()),
            },
            "vs_L0_lost_rows": {
                "mean_d_iou": float(d_l0[lost_m].mean()),
                "median_d_iou": float(np.median(d_l0[lost_m])),
            },
            "vs_fallback_lost_rows": {
                "mean_d_iou": float(d_fb.mean()),
                "median_d_iou": float(np.median(d_fb)),
                "n_intervention_ge_fallback": int((iou[lost_m] >= fallback[lost_m]).sum()),
            },
            "returned_to_pre": {
                "coverage05_lost": float((iou[lost_m] >= 0.5).mean()),
                "coverage075_lost": float((iou[lost_m] >= 0.75).mean()),
                "fallback_coverage05_lost": float((fallback[lost_m] >= 0.5).mean()),
                "fallback_coverage075_lost": float((fallback[lost_m] >= 0.75).mean()),
                "frac_lost_rows_intervention_ge_pre_iou": float((iou[lost_m] >= pre_iou[lost_m]).mean()),
                "note": "plan 6.1 asks whether the intervention merely returns to pre; "
                        "coverage@0.5/0.75 on the original lost rows vs the pre fallback answers it",
            },
        }
    out["v5_per_sample_and_return_to_pre"] = v5

    # ---------------------------------------------------------------- V3 gap
    tr = load_train()
    trs = make_sets(tr)
    htr = tr["head_in"]
    u_lmk = htr[trs["lost"]].mean(0) - htr[trs["kept"]].mean(0)
    u_lmk = u_lmk / np.linalg.norm(u_lmk)
    mu, sd = htr.mean(0), htr.std(0)
    sd[sd < 1e-8] = 1.0
    hs = (htr - mu) / sd
    cov = np.cov(hs.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    pca1 = eigvecs[:, -1]
    if pca1[np.argmax(np.abs(pca1))] < 0:
        pca1 = -pca1
    h = va["head_in"][pre].astype(np.float64)
    sigma = float(np.median(np.std(tr["head_in"], axis=0)))
    to_kept = htr[trs["kept"]].mean(0)[None, :] - h
    to_kept = to_kept / np.maximum(np.linalg.norm(to_kept, axis=1, keepdims=True), 1e-12)
    norm = np.linalg.norm(h, axis=1)
    v3 = {"sigma": sigma, "directions": {}}
    for dname, u in (("lost_minus_kept_mean", u_lmk[None, :]), ("pca1", pca1[None, :]),
                     ("to_kept_mean", to_kept)):
        for t in (1.0, 4.0):
            ht = h + t * sigma * u
            rel = (np.linalg.norm(ht, axis=1) - norm) / np.maximum(norm, 1e-12)
            v3["directions"].setdefault(dname, {})[f"t={t:g}"] = {
                "median_relative_norm_change": float(np.median(rel)),
                "p05": float(np.percentile(rel, 5)),
                "p95": float(np.percentile(rel, 95)),
            }
    v3["note"] = ("plan 4.4 lists feature-norm change only as a path explanation; "
                  "reported here for completeness, not used in any judgment")
    out["v3_feature_norm_change"] = v3

    # ---------------------------------------------------------------- plan 9 traceability
    out["plan9_traceability_fields"] = {
        "note": "plan 9 requires every visualization/experiment to keep the listed fields; "
                "they are stored in the artifacts, not enumerated in the report",
        "where": {
            "gt/query/flags/pre/l0/gt_corners": "l0_vis_val_full.npz columns (patch, q, ie/ip/il, pre_box, l0_box, gt_box, gt_corners)",
            "targets/target_semantics": "frozen_config.json protocol + per-analysis JSON notes",
            "probe_hyperparameters": "v2_metrics.json (alpha grid/selection, CV group, bootstrap)",
            "bootstrap_unit": "all metric JSONs: unit=original image id (patch[:5])",
            "script_version/commit": "frozen_config.provenance + git commit history",
            "intervention_protocol": "v5_metrics.json meta.decode/fallback + frozen_config.v5",
        },
    }

    (OUT_DIR / "plan_question_answers.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    print("wrote", OUT_DIR / "plan_question_answers.json")
    print("V2:", json.dumps(out["v2_lost_kept_and_aux_metrics"], indent=1)[:600])
    print("V1 pairs:", [(p["pair"], round(p["w_err"]["overlap_coefficient"], 3)) for p in overlaps])
    print("V5 returned_to_pre:", {k: round(v["returned_to_pre"]["coverage05_lost"], 4) for k, v in v5.items()})


if __name__ == "__main__":
    main()
