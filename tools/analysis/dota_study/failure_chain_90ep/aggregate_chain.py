#!/usr/bin/env python3
"""Aggregate frozen-checkpoint failure-chain shards (local only)."""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[4]
TOOLS = Path(__file__).resolve().parent
OUT = REPO / "out/dota_study/90ep_chain"
STAGES = ("E", "R", "pre", "L0", "L1", "L2", "L3", "L4", "L5", "final")
BIN_LABELS = ["<8", "[8,12)", "[12,16)", "[16,24)", "[24,32)", ">=32"]
GT_OUT_CODES = {0: "TP", 1: "CLASS", 2: "LOC", 3: "MISS"}
PRED_CODES = {1: "TP", 2: "CLASS", 3: "LOC", 4: "DUP", 5: "BG", 6: "BELOW"}
GROUPS = {"all": [0, 1, 2, 3, 4, 5], "<8": [0], "[8,16)": [0, 1, 2]}


def load_arrays(paths: list[str]) -> dict[str, np.ndarray]:
    ds = [np.load(p) for p in paths]
    keys = set(ds[0].files)
    for d in ds[1:]:
        keys &= set(d.files)
    out = {}
    for k in sorted(keys):
        a0 = ds[0][k]
        if a0.ndim == 0:
            out[k] = np.asarray([d[k].item() for d in ds])
        else:
            out[k] = np.concatenate([d[k] for d in ds], 0)
    return out


def _frac(num, den):
    if den is None:
        return float(num)
    return float(num) / float(den) if float(den) != 0 else float("nan")


def _sum_by_patch(gp, vals, P, dtype=np.float64):
    return np.bincount(gp, weights=vals.astype(np.float64), minlength=P).astype(dtype)


def _sum_by_patch_mask(gp, vals, mask, P):
    return np.bincount(gp[mask], weights=vals[mask].astype(np.float64), minlength=P).astype(np.float32)


def compute_per_image(d, base, P):
    gp_g = d["g_gpatch"].astype(np.int64)
    gp_q = d["q_gpatch"].astype(np.int64)
    gp_p = d["p_gpatch"].astype(np.int64)
    out = {}
    n_gt = _sum_by_patch(gp_g, np.ones_like(gp_g, dtype=np.float32), P)
    out["n_gt"] = n_gt.astype(np.float32)
    out["n_gt_bin"] = np.stack([_sum_by_patch(gp_g, (d["g_bin6"] == b).astype(np.float32), P)
                                for b in range(6)], 0).astype(np.float32)
    out["q_level"] = np.stack([_sum_by_patch(gp_q, (d["q_source_level"] == b).astype(np.float32), P)
                               for b in range(3)], 0).astype(np.float32)
    out["q_tiny_prior"] = _sum_by_patch(gp_q, d["q_is_tiny_prior"].astype(np.float32), P).astype(np.float32)
    out["q_tiny_mask"] = _sum_by_patch(gp_q, d["q_tiny_mask"].astype(np.float32), P).astype(np.float32)
    out["q_base_selected"] = _sum_by_patch(gp_q, d["q_base_selected"].astype(np.float32), P).astype(np.float32)
    out["q_group_tiny"] = _sum_by_patch(gp_q, (d["q_group"] == 1).astype(np.float32), P).astype(np.float32)
    out["q_group_rem"] = _sum_by_patch(gp_q, (d["q_group"] == 2).astype(np.float32), P).astype(np.float32)
    out["q_total"] = _sum_by_patch(gp_q, np.ones_like(gp_q, dtype=np.float32), P).astype(np.float32)

    # selected token centers / quota tokens per GT (sum by patch)
    out["g_selected_centers_sum"] = _sum_by_patch(gp_g, d["g_selected_centers_in_gt"].astype(np.float32), P)
    out["g_quota_tokens_sum"] = _sum_by_patch(gp_g, d["g_quota_tokens_in_gt"].astype(np.float32), P)
    for s in STAGES:
        cov = d[f"g_covered_{s}"].astype(np.float32)
        iou = d[f"g_iou_{s}"].astype(np.float32)
        out[f"cov_{s}"] = _sum_by_patch(gp_g, cov, P)
        out[f"iou_sum_{s}"] = _sum_by_patch(gp_g, iou, P)
        for grp, bl in GROUPS.items():
            m = np.isin(d["g_bin6"], bl)
            out[f"cov_{s}_{grp}"] = _sum_by_patch_mask(gp_g, cov, m, P)
            out[f"iou_sum_{s}_{grp}"] = _sum_by_patch_mask(gp_g, iou, m, P)
            if s not in ("E", "R"):
                out[f"surv_{s}_{grp}"] = _sum_by_patch_mask(gp_g, d[f"g_survival_from_E_{s}"].astype(np.float32), m, P)
        for b in range(6):
            mb = (d["g_bin6"] == b)
            out[f"cov_{s}_b{b}"] = _sum_by_patch_mask(gp_g, cov, mb, P)
            out[f"iou_sum_{s}_b{b}"] = _sum_by_patch_mask(gp_g, iou, mb, P)
            if s not in ("E", "R"):
                out[f"surv_{s}_b{b}"] = _sum_by_patch_mask(
                    gp_g, d[f"g_survival_from_E_{s}"].astype(np.float32), mb, P)
        if s not in ("E", "R"):
            out[f"surv_{s}"] = _sum_by_patch(gp_g, d[f"g_survival_from_E_{s}"].astype(np.float32), P)
            out[f"sameq_{s}"] = _sum_by_patch(gp_g, d[f"g_same_q_from_E_{s}"].astype(np.float32), P)
        if f"g_iou_nmod_{s}" in d:
            out[f"nmod_iou_sum_{s}"] = _sum_by_patch(gp_g, d[f"g_iou_nmod_{s}"].astype(np.float32), P)
            out[f"nmod_cov_{s}"] = _sum_by_patch(gp_g, (d[f"g_iou_nmod_{s}"] >= 0.5).astype(np.float32), P)
    # final outcomes by GT
    for code, name in GT_OUT_CODES.items():
        mask = d["g_final_outcome"] == code
        out[f"gtout_{name}"] = _sum_by_patch(gp_g, mask.astype(np.float32), P)
        for grp, bl in GROUPS.items():
            m = mask & np.isin(d["g_bin6"], bl)
            out[f"gtout_{name}_{grp}"] = _sum_by_patch(gp_g, m.astype(np.float32), P)
        for b in range(6):
            mb = mask & (d["g_bin6"] == b)
            out[f"gtout_{name}_b{b}"] = _sum_by_patch(gp_g, mb.astype(np.float32), P)
    out["g_final_best_iou_sum"] = _sum_by_patch(gp_g, d["g_final_best_iou"].astype(np.float32), P)
    # predictions
    out["pred_total"] = _sum_by_patch(gp_p, np.ones_like(gp_p, dtype=np.float32), P)
    for code, name in PRED_CODES.items():
        out[f"pred_{name}"] = _sum_by_patch(gp_p, (d["p_outcome"] == code).astype(np.float32), P)
    out["pred_high_bg"] = _sum_by_patch(gp_p, d["p_high_bg"].astype(np.float32), P)
    out["pred_score_sum"] = _sum_by_patch(gp_p, d["p_score"].astype(np.float32), P)
    out["pred_eligible"] = _sum_by_patch(gp_p, (d["p_outcome"] != 6).astype(np.float32), P)
    # query final outcome counts
    for code, name in {1: "TP", 2: "CLASS", 3: "LOC", 4: "DUP", 5: "BG"}.items():
        out[f"qout_{name}"] = _sum_by_patch(gp_q, (d["q_outcome_final"] == code).astype(np.float32), P)
    # mechanism scalar arrays are per-patch already
    for k in d:
        if k.startswith("m_"):
            arr = np.asarray(d[k], np.float64)
            if arr.ndim == 0:
                arr = arr.reshape(1)
            if len(arr) != P:
                # scalar trace may be broadcast per shard weirdly; only keep when aligned
                continue
            out[k] = arr.astype(np.float32)
    # schloss / sch2 per-GT mechanism (sum by bin)
    for k in ("g_size_gain", "g_disp_center_px", "g_mag_center", "g_detJ", "g_zoom_center",
              "g_warped_area_ratio", "g_density_center_ratio", "g_ws_short_px"):
        if k in d:
            vals = d[k].astype(np.float32)
            out[f"{k}_sum"] = _sum_by_patch(gp_g, vals, P)
            for grp, bl in GROUPS.items():
                out[f"{k}_sum_{grp}"] = _sum_by_patch_mask(gp_g, vals, np.isin(d["g_bin6"], bl), P)
    if "q_delta_content_l2" in d:
        for k in ("q_delta_content_l2", "q_delta_c_rel", "q_delta_box_px", "q_delta_box_logit_l2",
                  "q_delta_theta_deg", "q_pre_post_iou"):
            if k in d:
                out[f"{k}_sum"] = _sum_by_patch(gp_q, d[k].astype(np.float32), P)
    return out


def point_summary(d, base, per, P):
    gp_g = d["g_gpatch"].astype(np.int64)
    gp_q = d["q_gpatch"].astype(np.int64)
    gp_p = d["p_gpatch"].astype(np.int64)
    n_gt_all = len(gp_g)
    n_gt_expected = int(base["gt_offsets"][len(base["patches"])])
    bin6 = d["g_bin6"]
    bin_counts = {BIN_LABELS[b]: int((bin6 == b).sum()) for b in range(6)}
    s = {"n_patches": P, "n_gt": n_gt_all, "n_gt_expected": n_gt_expected,
         "n_query_rows": len(gp_q), "n_pred_rows": len(gp_p),
         "bin_counts": bin_counts,
         "checks": {
             "gt_rows_expected": bool(n_gt_all == n_gt_expected),
             "q_rows_300_per_patch": bool(len(gp_q) == P * 300),
             "pred_rows_300_per_patch": bool(len(gp_p) == P * 300),
             "gt_outcome_sum": bool(sum((d["g_final_outcome"] == c).sum() for c in range(4)) == n_gt_all),
             "q_boxes_finite": bool(np.isfinite(d["q_box_final"]).all()),
             "query_scores_finite": bool(np.isfinite(d["q_score_final"]).all()),
         }}
    funnel = {}
    for st in STAGES:
        cov = d[f"g_covered_{st}"].astype(np.float64)
        iou = d[f"g_iou_{st}"].astype(np.float64)
        row = {"n": n_gt_all, "covered_rate": _frac(cov.sum(), n_gt_all),
               "mean_iou": _frac(iou.sum(), n_gt_all)}
        for grp, bl in GROUPS.items():
            m = np.isin(bin6, bl)
            row[f"covered_rate_{grp}"] = _frac(cov[m].sum(), m.sum())
            row[f"mean_iou_{grp}"] = _frac(iou[m].sum(), m.sum())
            row[f"n_{grp}"] = int(m.sum())
        row["by_bin"] = {}
        for b in range(6):
            m = bin6 == b
            row["by_bin"][BIN_LABELS[b]] = {
                "n": int(m.sum()),
                "covered_rate": _frac(cov[m].sum(), m.sum()),
                "mean_iou": _frac(iou[m].sum(), m.sum()),
            }
        if st not in ("E", "R"):
            surv = d[f"g_survival_from_E_{st}"].astype(np.float64)
            same = d[f"g_same_q_from_E_{st}"].astype(np.float64)
            ev = cov if st == "E" else d["g_covered_E"].astype(np.float64)
            row["survival_rate"] = _frac(surv.sum(), ev.sum())
            row["same_q_rate"] = _frac(same.sum(), n_gt_all)
            for grp, bl in GROUPS.items():
                m = np.isin(bin6, bl)
                row[f"survival_rate_{grp}"] = _frac(surv[m].sum(), ev[m].sum())
                row[f"same_q_rate_{grp}"] = _frac(same[m].sum(), m.sum())
            for b in range(6):
                m = bin6 == b
                row["by_bin"][BIN_LABELS[b]]["survival_rate"] = _frac(surv[m].sum(), ev[m].sum())
                row["by_bin"][BIN_LABELS[b]]["same_q_rate"] = _frac(same[m].sum(), m.sum())
        if f"g_iou_nmod_{st}" in d:
            niou = d[f"g_iou_nmod_{st}"].astype(np.float64)
            row["nmod_covered_rate"] = _frac((niou >= 0.5).sum(), n_gt_all)
            row["nmod_mean_iou"] = _frac(niou.sum(), n_gt_all)
        funnel[st] = row
    s["funnel"] = funnel
    # token support
    vc = base["g_vit_centers_in_poly"][:n_gt_all].astype(np.float64)
    vi = base["g_vit_tokens_intersect"][:n_gt_all].astype(np.float64)
    s["token_support"] = {
        "vit_centers_in_gt_mean": float(vc.mean()),
        "vit_centers_zero_frac": float((vc == 0).mean()),
        "vit_tokens_intersect_mean": float(vi.mean()),
        "best_token_dist_px_mean": float(base["g_best_token_dist_px"][:n_gt_all].mean()),
        "selected_centers_in_gt_mean_per_gt": float(d["g_selected_centers_in_gt"].mean()),
        "selected_centers_in_gt_total": int(d["g_selected_centers_in_gt"].sum()),
        "quota_tokens_in_gt_mean_per_gt": float(d["g_quota_tokens_in_gt"].mean()),
        "by_bin": {},
    }
    for b in range(6):
        m = bin6 == b
        s["token_support"]["by_bin"][BIN_LABELS[b]] = {
            "n": int(m.sum()),
            "vit_centers_in_gt_mean": float(vc[m].mean()) if m.any() else None,
            "vit_centers_zero_frac": float((vc[m] == 0).mean()) if m.any() else None,
            "selected_centers_in_gt_mean": float(d["g_selected_centers_in_gt"][m].mean()) if m.any() else None,
            "quota_tokens_in_gt_mean": float(d["g_quota_tokens_in_gt"][m].mean()) if m.any() else None,
        }
    # selection and query
    ql = d["q_source_level"].astype(np.int64)
    sel = {
        "level_counts": {int(l): int((ql == l).sum()) for l in range(3)},
        "level_fraction": {int(l): _frac((ql == l).sum(), len(ql)) for l in range(3)},
        "tiny_prior_fraction": float(d["q_is_tiny_prior"].mean()),
        "tiny_prior_count_per_patch": _frac(d["q_is_tiny_prior"].sum(), P),
        "tiny_mask_count_per_patch": _frac(d["q_tiny_mask"].sum(), P),
        "base_selected_count_per_patch": _frac(d["q_base_selected"].sum(), P),
        "group_counts": {int(g): int((d["q_group"] == g).sum()) for g in np.unique(d["q_group"])},
        "enc_score_mean": float(d["q_enc_score"].mean()),
        "enc_score_median": float(np.median(d["q_enc_score"])),
        "enc_max_prob_mean": float(d["q_enc_cls_prob"].mean()),
    }
    s["selection"] = sel
    # final GT outcomes
    gout = {}
    for code, name in GT_OUT_CODES.items():
        mask = d["g_final_outcome"] == code
        gout[name] = {"count": int(mask.sum()), "rate": _frac(mask.sum(), n_gt_all),
                      "by_bin": {}}
        for b in range(6):
            bm = bin6 == b
            gout[name]["by_bin"][BIN_LABELS[b]] = {
                "count": int((mask & bm).sum()),
                "rate": _frac((mask & bm).sum(), bm.sum()) if bm.any() else None,
            }
    s["gt_final_outcomes"] = gout
    # predictions
    pr = {}
    for code, name in PRED_CODES.items():
        mask = d["p_outcome"] == code
        pr[name] = {"count": int(mask.sum()), "per_patch": _frac(mask.sum(), P),
                    "per_gt": _frac(mask.sum(), n_gt_all)}
    pr["high_bg"] = {"count": int(d["p_high_bg"].sum()), "per_patch": _frac(d["p_high_bg"].sum(), P)}
    elig = d["p_outcome"] != 6
    pr["eligible_per_patch"] = _frac(elig.sum(), P)
    pr["score_ge_0.5"] = {"count": int((d["p_score"] >= 0.5).sum())}
    pr["score_mean"] = float(d["p_score"][elig].mean()) if elig.any() else None
    s["pred_outcomes"] = pr
    # query final outcomes
    qo = {}
    for code, name in {1: "TP", 2: "CLASS", 3: "LOC", 4: "DUP", 5: "BG"}.items():
        mask = d["q_outcome_final"] == code
        qo[name] = {"count": int(mask.sum()), "rate_of_all_q": _frac(mask.sum(), len(ql))}
    qo["none"] = {"count": int((d["q_outcome_final"] == -1).sum())}
    s["query_final_outcomes"] = qo
    # mechanism scalars
    mech = {}
    for k in sorted(d.keys()):
        if k.startswith("m_") and k != "m_resid_ratio":
            a = np.asarray(d[k], np.float64)
            if a.size == 0:
                continue
            mech[k] = {"mean": float(np.nanmean(a)), "median": float(np.nanmedian(a)),
                       "p95": float(np.nanpercentile(a, 95)), "min": float(np.nanmin(a)),
                       "max": float(np.nanmax(a))}
    s["mechanism_scalars"] = mech
    # d3 query-level deltas
    if "q_delta_content_l2" in d:
        d3 = {}
        for k in ("q_delta_content_l2", "q_pre_content_l2", "q_delta_c_rel", "q_delta_box_px",
                  "q_delta_box_logit_l2", "q_delta_theta_deg", "q_pre_post_iou"):
            if k in d:
                a = d[k].astype(np.float64)
                d3[k] = {"mean": float(a.mean()), "median": float(np.median(a)),
                         "p95": float(np.percentile(a, 95)), "max": float(a.max()),
                         "frac_nonzero": float((np.abs(a) > 1e-6).mean())}
        s["d3_query_mechanism"] = d3
    # sch2 per-GT mechanisms
    if "g_size_gain" in d:
        sch2 = {}
        for k in ("g_size_gain", "g_disp_center_px", "g_mag_center", "g_detJ", "g_zoom_center",
                  "g_warped_area_ratio", "g_density_center_ratio", "g_ws_short_px"):
            a = d[k].astype(np.float64)
            sch2[k] = {"mean": float(a.mean()), "median": float(np.median(a)),
                       "p90": float(np.percentile(a, 90)), "max": float(a.max()),
                       "min": float(a.min()), "by_bin": {}}
            for b in range(6):
                m = bin6 == b
                sch2[k]["by_bin"][BIN_LABELS[b]] = {
                    "mean": float(a[m].mean()) if m.any() else None,
                    "median": float(np.median(a[m])) if m.any() else None,
                }
        sch2["fold_rate_gt_center"] = float((d["g_detJ"] <= 0).mean())
        s["d1_sch2_gt_mechanism"] = sch2
        s["d1_sch2_nmod"] = {
            "E_cov": funnel["E"].get("nmod_covered_rate"),
            "final_cov": funnel["final"].get("nmod_covered_rate"),
            "E_mean_iou": funnel["E"].get("nmod_mean_iou"),
            "final_mean_iou": funnel["final"].get("nmod_mean_iou"),
        }
    # d5 selection by tiny/remainder group
    if "q_group" in d and (d["q_group"] == 1).any():
        d5 = {}
        for g in (1, 2):
            gm = d["q_group"] == g
            d5[f"group{g}"] = {
                "count": int(gm.sum()),
                "p3_frac": _frac((ql[gm] == 0).sum(), gm.sum()),
                "tiny_prior_frac": float(d["q_is_tiny_prior"][gm].mean()),
                "base_selected_frac": float(d["q_base_selected"][gm].mean()),
                "score_final_mean": float(d["q_score_final"][gm].mean()),
            }
            for name in ("TP", "CLASS", "LOC", "DUP", "BG"):
                pass
            qo_g = {name: int(((d["q_outcome_final"] == code) & gm).sum())
                    for code, name in {1: "TP", 2: "CLASS", 3: "LOC", 4: "DUP", 5: "BG"}.items()}
            qo_g["none"] = int((((d["q_outcome_final"] == -1) & gm).sum()))
            d5[f"group{g}"]["outcomes"] = qo_g
        s["d5_group_mechanism"] = d5
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--models", nargs="*", default=None)
    args = ap.parse_args()
    out = Path(args.out)
    reg = json.loads((TOOLS / "registry_90ep.json").read_text(encoding="utf-8"))
    base = np.load(out / "gt_base.npz")
    P = len(base["patches"])
    models = args.models or list(reg["models"].keys())
    summaries = {}
    per_img = {}
    agg_dir = out / "aggregates"
    agg_dir.mkdir(parents=True, exist_ok=True)
    for m in models:
        if m == "yolo11x_obb":
            continue
        entry = reg["models"][m]
        summaries[m] = {}
        per_img[m] = {}
        for ck in entry["weights"]:
            fs = sorted(glob.glob(str(out / "shards" / m / ck / "shard_*.npz")))
            done = (out / "shards" / m / ck / "_DONE").exists()
            if not done or not fs:
                print(f"[skip] {m}/{ck} not collected")
                continue
            d = load_arrays(fs)
            # Always take GT size bins from the current gt_base (legacy
            # poly_short_side bins), so shards collected before a bin fix are
            # aggregated with the same protocol.
            gp0 = d["g_gpatch"].astype(np.int64)
            gi0 = d["g_gt_idx"].astype(np.int64) if "g_gt_idx" in d else np.arange(len(gp0), dtype=np.int64)
            if "g_gt_idx" in d:
                d["g_bin6"] = base["g_bin6"][base["gt_offsets"][gp0] + gi0]
            else:
                d["g_bin6"] = base["g_bin6"][: len(gp0)]
            pi = compute_per_image(d, base, P)
            per_img[m][ck] = {k: v for k, v in pi.items()}
            np.savez_compressed(agg_dir / f"{m}_{ck}_per_image.npz", **pi)
            sm = point_summary(d, base, pi, P)
            sm["checkpoint_epoch"] = entry["checkpoint_epochs"].get(ck)
            sm["role"] = entry["role"]
            sm["training_epochs"] = entry["training_epochs"]
            sm["config"] = entry["config"]
            summaries[m][ck] = sm
            print(f"[agg] {m}/{ck} gt={sm['n_gt']} checks={sm['checks']}", flush=True)
            del d, pi
    (agg_dir / "summary.json").write_text(json.dumps(summaries, ensure_ascii=False, indent=1), encoding="utf-8")
    # ---- paired cluster bootstrap (original DOTA source image = orig_id), same ckpt tag
    # Resample original source images (not patches independently): all patches
    # derived from one DOTA image enter/leave together. Cluster-level sums are
    # resampled with replacement (B=2000 fixed seed=20261230 by default).
    base_model = "sfz"
    rng = np.random.default_rng(20261230)
    nboot = args.n_boot
    patch_names = [p.decode("utf-8") if isinstance(p, bytes) else str(p) for p in base["patches"]]
    orig_ids = [Path(p).name.split("__")[0] for p in patch_names]
    uniq = sorted(set(orig_ids))
    cid = {name: i for i, name in enumerate(uniq)}
    cluster = np.asarray([cid[x] for x in orig_ids], dtype=np.int64)
    C = len(uniq)
    if C < 2 or len(cluster) != P:
        raise RuntimeError(f"invalid cluster structure: P={P}, C={C}")
    print(f"[boot] patch-independent sampling disabled; clusters(orig_id)={C}, patches={P}, nboot={nboot}, seed=20261230", flush=True)
    boot = {}
    samp = rng.integers(0, C, size=(nboot, C))

    def cluster_sum(a):
        a = np.asarray(a, dtype=np.float64)
        if a.ndim == 1 and a.shape[0] == P:
            return np.bincount(cluster, weights=a, minlength=C).astype(np.float64)
        if a.ndim == 0:
            return np.full(C, float(a), dtype=np.float64)
        raise ValueError(f"unsupported bootstrap array shape {a.shape}")

    def boot_ratio_for(num, den):
        nc = cluster_sum(num)
        dc = cluster_sum(den)
        nb = nc[samp].sum(axis=1)
        db = dc[samp].sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            r = nb / db
        return r

    def metric_specs(pi):
        specs = {}
        n_gt_p = pi["n_gt"]
        for grp, bl in GROUPS.items():
            den_bin = sum(pi["n_gt_bin"][b] for b in bl)
            for st in ("E", "pre", "L0", "final"):
                specs[f"cov_{st}_{grp}"] = (pi[f"cov_{st}_{grp}"], den_bin)
            for st in ("L0", "final"):
                if f"surv_{st}_{grp}" in pi:
                    specs[f"surv_{st}_given_E_{grp}"] = (pi[f"surv_{st}_{grp}"], pi[f"cov_E_{grp}"])
            for name in GT_OUT_CODES.values():
                specs[f"gtout_{name}_{grp}"] = (pi[f"gtout_{name}_{grp}"], den_bin)
        for b in range(6):
            den_b = pi["n_gt_bin"][b]
            for st in ("E", "R", "pre", "L0", "L1", "L2", "L3", "L4", "L5", "final"):
                specs[f"cov_{st}_b{b}"] = (pi[f"cov_{st}_b{b}"], den_b)
                specs[f"iou_{st}_b{b}"] = (pi[f"iou_sum_{st}_b{b}"], den_b)
                if st not in ("E", "R"):
                    specs[f"surv_{st}_given_E_b{b}"] = (pi[f"surv_{st}_b{b}"], pi[f"cov_E_b{b}"])
            for name in GT_OUT_CODES.values():
                specs[f"gtout_{name}_b{b}"] = (pi[f"gtout_{name}_b{b}"], den_b)
        for st in ("E", "pre", "L0", "final"):
            specs[f"iou_{st}_all"] = (pi[f"iou_sum_{st}"], n_gt_p)
            specs[f"cov_{st}_all"] = (pi[f"cov_{st}"], n_gt_p)
        specs["tok_centers_in_gt"] = (pi["g_selected_centers_sum"], n_gt_p)
        specs["quota_tokens_in_gt"] = (pi["g_quota_tokens_sum"], n_gt_p)
        specs["P3_selected_frac"] = (pi["q_level"][0], pi["q_total"])
        specs["tiny_prior_frac"] = (pi["q_tiny_prior"], pi["q_total"])
        for name in ("TP", "CLASS", "LOC", "DUP", "BG"):
            specs[f"pred_{name}_per_gt"] = (pi[f"pred_{name}"], n_gt_p)
        specs["pred_high_bg_per_patch"] = (pi["pred_high_bg"], np.ones(P))
        specs["gt_final_best_iou_mean"] = (pi["g_final_best_iou_sum"], n_gt_p)
        for k in sorted(pi.keys()):
            if k.startswith("m_") and k != "m_resid_ratio":
                specs[k] = (pi[k], np.ones(P))
        # sch2 GT mechanism means
        for k in ("g_size_gain_sum", "g_disp_center_px_sum", "g_mag_center_sum", "g_detJ_sum",
                  "g_zoom_center_sum", "g_warped_area_ratio_sum", "g_density_center_ratio_sum"):
            if k in pi:
                specs[k.replace("_sum", "")] = (pi[k], n_gt_p)
        # d3 query mechanism means
        for k in ("q_delta_content_l2_sum", "q_delta_c_rel_sum", "q_delta_box_px_sum",
                  "q_delta_box_logit_l2_sum", "q_delta_theta_deg_sum", "q_pre_post_iou_sum"):
            if k in pi:
                specs[k.replace("_sum", "")] = (pi[k], pi["q_total"])
        return specs
    # prepare paired cluster bootstrap per model/ckpt against sfz same ckpt
    for ck in ("last", "best2"):
        if base_model not in per_img or ck not in per_img[base_model]:
            continue
        base_specs = metric_specs(per_img[base_model][ck])
        base_boot = {}
        for name, (num, den) in base_specs.items():
            base_boot[name] = boot_ratio_for(num, den)
        for m in models:
            if m == "yolo11x_obb" or m == base_model:
                continue
            if ck not in per_img.get(m, {}):
                continue
            ms_specs = metric_specs(per_img[m][ck])
            bres = {}
            for name in sorted(set(ms_specs) | set(base_specs)):
                if name not in ms_specs:
                    continue
                mn, md = ms_specs[name]
                m_r = boot_ratio_for(mn, md)
                point_m = _frac(np.asarray(mn, np.float64).sum(), np.asarray(md, np.float64).sum())
                ok_m = np.isfinite(m_r)
                if name not in base_specs:
                    # Mechanism-specific metric not defined for baseline: report
                    # the model's own cluster-bootstrap mean + CI (no paired diff).
                    if ok_m.sum() == 0:
                        continue
                    mlo, mhi = np.percentile(m_r[ok_m], [2.5, 97.5])
                    bres[name] = {
                        "point_model": point_m, "point_base": None, "point_diff": None,
                        "ci95_model": [float(mlo), float(mhi)], "ci95_diff": None,
                        "boot_model_mean": float(np.mean(m_r[ok_m])),
                        "boot_model_sd": float(np.std(m_r[ok_m], ddof=1)),
                        "n_boot_ok": int(ok_m.sum()),
                    }
                    continue
                bn, bd = base_specs[name]
                b_r = base_boot[name]
                point_b = _frac(np.asarray(bn, np.float64).sum(), np.asarray(bd, np.float64).sum())
                diff = m_r - b_r
                ok = np.isfinite(diff)
                if ok.sum() == 0:
                    continue
                lo, hi = np.percentile(diff[ok], [2.5, 97.5])
                bres[name] = {
                    "point_model": point_m, "point_base": point_b, "point_diff": point_m - point_b,
                    "ci95_diff": [float(lo), float(hi)],
                    "boot_diff_mean": float(np.mean(diff[ok])),
                    "boot_diff_sd": float(np.std(diff[ok], ddof=1)),
                    "n_boot_ok": int(ok.sum()),
                }
            boot[f"{m}__{ck}__vs__{base_model}"] = bres
            print(f"[boot] {m}/{ck} metrics={len(bres)}", flush=True)
    (agg_dir / "bootstrap.json").write_text(json.dumps(boot, ensure_ascii=False, indent=1), encoding="utf-8")
    (agg_dir / "bootstrap_meta.json").write_text(json.dumps({
        "resampling_unit": "original DOTA source image (orig_id = patch filename prefix before '__')",
        "n_patches": P, "n_clusters": C, "n_boot": nboot, "rng_seed": 20261230,
        "ci_method": "percentile 2.5/97.5 of paired cluster-bootstrap diff (model - baseline sfz, same checkpoint tag)",
        "note": "m_resid_ratio excluded: legacy denominator rms(naive_resid)=0 for d1_sch1 (input/output both 1024)",
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print("[agg] DONE")


if __name__ == "__main__":
    main()
