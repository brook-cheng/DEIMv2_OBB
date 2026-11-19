"""V5: head-input interventions under protocol A (plan v1.3 section 6).

Protocol A: fixed original pre box, target, angle offset, decode basis.
Only head_input is modified; decode = head0(h') -> softmax@project -> dist4,
dist5 = [dist4, original deta_theta], box = distance2bbox_obb(pre_phys, dist5, 4).

Interventions (parameters fitted on TRAIN, frozen before val):
  I1 readout_shift : h' = h + a_w*sigma*u_rw + a_h*sigma*u_rh
      a_* = median(train pre-covered: target - pred) / sensitivity along u_*
      sensitivity = central difference at t=±0.5sigma (4000-row train subset, seed)
      cap |a| <= 10 (sigma units)
  I2 l2_normalize  : h' = h * c / ||h||, c = median ||h|| (train pre-covered)
  I3 zero_topk     : zero the 16 channels with largest mean |d(mode_w+mode_h)/dh|
      (estimated on 2000 train lost rows, seed)

Baselines: L0 (original), pre, and the GT-conditioned ORACLE fallback
(lost rows -> pre, kept rows -> L0). Per C02 the fallback is NOT a deployable
patch; step-3 failure = "not proven superior to fallback" (never "equivalent").

Admission (frozen, plan 6.5):
  step1: mean dCov@0.5 (pre-covered, vs L0) >= +1.0pp with CI lower > 0
  step2: mean dCov@0.5 (kept, vs L0) >= -1.0pp with CI lower > -2.0pp
  step3: mean dCov@0.75 (original lost, vs fallback) >= +1.0pp with CI lower > 0
  step4: not driven by a single class (top-class share of positive-mass < 60%)

Also: C01 fgl-vs-diagnostic target fidelity check.

Outputs: v5_metrics.json, v5_forest.png
"""
from __future__ import annotations

import numpy as np
import torch
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common import (  # noqa: E402
    load_frozen_config, load_train, load_val_unified, make_sets, match_gt,
    mode_targets, fgl_mode_targets, modes_from_4_np, to_quads, poly_iou,
    cluster_bootstrap_mean, orig_ids, save_json, OUT_DIR, load_model_heads,
)
from engine.deim.dfine_utils import distance2bbox_obb  # noqa: E402

SEED = 20261119
N_ITER = 2000


def cov(iou, thr):
    return (iou >= thr).astype(np.float64)


def iou_with_gt(boxes, gt_boxes, hw=(1024, 1024)):
    q1 = to_quads(boxes)
    q2 = to_quads(gt_boxes)
    out = np.empty(len(q1))
    for i in range(len(q1)):
        out[i] = poly_iou(q1[i], q2[i])
    return out


def main():
    cfg = load_frozen_config()
    v5c = cfg["v5"]
    thr_gain = v5c["thresholds"]["delta_gain_pp"]
    thr_keep = v5c["thresholds"]["delta_keep_pp"]
    keep_ci = v5c["thresholds"]["kept_ci_lower_pp"]
    thr_q = v5c["thresholds"]["delta_quality_pp"]

    tr = load_train()
    va = load_val_unified()
    trs, vas = make_sets(tr), make_sets(va)
    mtr = trs["pre"]
    mva = vas["pre"]

    head0, project, reg_scale = load_model_heads(device="cuda:0")
    print(f"reg_scale={reg_scale}, project[:6]={project[:6].tolist()}")

    # ------------------------------------------------------------------
    # Fit intervention parameters on TRAIN
    # ------------------------------------------------------------------
    htr = tr["head_in"][mtr].astype(np.float32)
    pre_tr = tr["pre_box"][mtr]
    gt_tr = gtm_tr = None
    gtm_tr, _ = match_gt(pre_tr, tr["gt_box"][mtr])
    tw_tr, th_tr = mode_targets(pre_tr, gtm_tr)

    def head_modes_np(h_rows, device="cuda:0"):
        x = torch.tensor(h_rows, dtype=torch.float32, device=device)
        with torch.no_grad():
            logits = head0(x).reshape(-1, 4, 33)
            d4 = (torch.softmax(logits, -1) @ project).cpu().numpy()
        return d4[:, 0] + d4[:, 2], d4[:, 1] + d4[:, 3]

    rng = np.random.default_rng(SEED)
    sigma = float(np.median(np.std(tr["head_in"], axis=0)))

    # ---- I1 parameters ----
    mw0, mh0 = head_modes_np(htr)
    err_w = tw_tr - mw0
    err_h = th_tr - mh0

    # readout directions (same construction as V3)
    W = head0.layers[-1].weight.detach().cpu().numpy().reshape(4, 33, 256)
    u_rw = (W[0].mean(0) + W[2].mean(0))
    u_rw /= np.linalg.norm(u_rw)
    u_rh = (W[1].mean(0) + W[3].mean(0))
    u_rh /= np.linalg.norm(u_rh)

    sub = rng.choice(len(htr), size=4000, replace=False)
    hsub = htr[sub]
    t05 = 0.5 * sigma
    mw_p, _ = head_modes_np(hsub + t05 * u_rw)
    mw_m, _ = head_modes_np(hsub - t05 * u_rw)
    s_w = float(((mw_p - mw_m) / (2 * t05)).mean())
    _, mh_p = head_modes_np(hsub + t05 * u_rh)
    _, mh_m = head_modes_np(hsub - t05 * u_rh)
    s_h = float(((mh_p - mh_m) / (2 * t05)).mean())
    a_w = float(np.median(err_w) / s_w) if abs(s_w) > 1e-8 else 0.0
    a_h = float(np.median(err_h) / s_h) if abs(s_h) > 1e-8 else 0.0
    a_w = float(np.clip(a_w, -10, 10))
    a_h = float(np.clip(a_h, -10, 10))
    print(f"I1: median err_w={np.median(err_w):+.4f} s_w={s_w:+.4f} a_w={a_w:+.3f} sigma; "
          f"median err_h={np.median(err_h):+.4f} s_h={s_h:+.4f} a_h={a_h:+.3f} sigma")

    # ---- I2 parameter ----
    norms = np.linalg.norm(htr, axis=1)
    c_norm = float(np.median(norms))
    print(f"I2: median norm (train pre-covered) = {c_norm:.4f}")

    # ---- I3 parameter: top-16 channels by mean |grad| on train lost ----
    mtr_lost = trs["lost"]
    hl = tr["head_in"][mtr_lost].astype(np.float32)
    idx = rng.choice(len(hl), size=min(2000, len(hl)), replace=False)
    x = torch.tensor(hl[idx], dtype=torch.float32, device="cuda:0", requires_grad=True)
    logits = head0(x).reshape(-1, 4, 33)
    d4 = (torch.softmax(logits, -1) @ project)
    loss = (d4[:, 0] + d4[:, 2] + d4[:, 1] + d4[:, 3]).mean()
    loss.backward()
    grad = x.grad.detach().cpu().numpy()
    chan_imp = np.abs(grad).mean(0)
    topk = np.argsort(-chan_imp)[:16]
    print(f"I3: top-16 channels: {topk.tolist()}")

    # ------------------------------------------------------------------
    # Apply to VAL pre-covered rows, protocol-A decode
    # ------------------------------------------------------------------
    h = va["head_in"][mva].astype(np.float32)
    pre = va["pre_box"][mva]
    gt = va["gt_box"][mva]
    deta = va["distance"][mva][:, 4]
    il = va["il"][mva]
    ip = va["ip"][mva]
    groups = orig_ids(va["patch"])[np.where(mva)[0]]
    cls_va = va["cls"][np.where(mva)[0]]
    N = len(h)
    lost_m = vas["lost"][np.where(mva)[0]]
    kept_m = vas["kept"][np.where(mva)[0]]
    print(f"val pre-covered rows: {N} (lost {int(lost_m.sum())}, kept {int(kept_m.sum())})")

    def decode(hp):
        x = torch.tensor(hp, dtype=torch.float32, device="cuda:0")
        with torch.no_grad():
            logits = head0(x).reshape(-1, 4, 33)
            d4 = (torch.softmax(logits, -1) @ project).cpu().numpy()
        d5 = np.concatenate([d4, deta[:, None]], axis=1)
        box = distance2bbox_obb(torch.tensor(pre, dtype=torch.float32),
                                torch.tensor(d5, dtype=torch.float32),
                                reg_scale).numpy()
        return iou_with_gt(box, gt)

    iou_i1 = decode(h + a_w * sigma * u_rw + a_h * sigma * u_rh)
    hnorm = np.linalg.norm(h, axis=1, keepdims=True)
    hnorm[hnorm < 1e-9] = 1.0
    iou_i2 = decode(h * (c_norm / hnorm))
    h3 = h.copy()
    h3[:, topk] = 0.0
    iou_i3 = decode(h3)

    fallback_iou = np.where(lost_m, ip, il)  # C02: GT-conditioned oracle
    interventions = {
        "I1_readout_shift": iou_i1,
        "I2_l2_normalize": iou_i2,
        "I3_zero_topk16": iou_i3,
    }

    # ------------------------------------------------------------------
    # Metrics + CIs
    # ------------------------------------------------------------------
    def paired_ci(d, g, n_iter=N_ITER):
        est, lo, hi, _ = cluster_bootstrap_mean(d, g, n_iter=n_iter, seed=SEED, ci=0.95)
        return est, lo, hi

    results = {
        "fitted_params": {
            "sigma": sigma, "a_w_sigma": a_w, "a_h_sigma": a_h,
            "sensitivity_w": s_w, "sensitivity_h": s_h,
            "median_train_err_w": float(np.median(err_w)),
            "median_train_err_h": float(np.median(err_h)),
            "i2_norm": c_norm, "i3_channels": topk.tolist(),
        },
        "baseline_coverage": {
            "L0@0.5_overall": float(cov(il, 0.5).mean()),
            "L0@0.5_lost": float(cov(il[lost_m], 0.5).mean()) if lost_m.any() else None,
            "L0@0.5_kept": float(cov(il[kept_m], 0.5).mean()) if kept_m.any() else None,
            "pre@0.5_overall": float(cov(ip, 0.5).mean()),
            "fallback@0.5_overall": float(cov(fallback_iou, 0.5).mean()),
            "fallback@0.75_lost": float(cov(fallback_iou[lost_m], 0.75).mean()) if lost_m.any() else None,
            "L0@0.75_lost": float(cov(il[lost_m], 0.75).mean()) if lost_m.any() else None,
        },
        "interventions": {},
        "fallback_role": "gt_conditioned_oracle (C02): NOT a deployable patch",
        "admission_thresholds_pp": {"gain": thr_gain, "keep": thr_keep,
                                    "kept_ci_lower": keep_ci, "quality": thr_q},
    }

    for name, iou in interventions.items():
        d_overall = cov(iou, 0.5) - cov(il, 0.5)
        d_kept = cov(iou[kept_m], 0.5) - cov(il[kept_m], 0.5)
        d_lost75 = cov(iou[lost_m], 0.75) - cov(fallback_iou[lost_m], 0.75)
        m1 = paired_ci(d_overall, groups)
        m2 = paired_ci(d_kept, groups[kept_m])
        m3 = paired_ci(d_lost75, groups[lost_m])

        # step 4: class driver on positive mass of overall delta
        pos = d_overall[d_overall > 0]
        top_share, top_cls = 0.0, None
        if len(pos):
            mass = 0.0
            shares = {}
            for c in np.unique(cls_va):
                m = np.where((cls_va == c) & (d_overall > 0))[0]
                shares[str(c)] = float(d_overall[m].sum())
                mass += d_overall[m].sum()
            if mass > 0:
                top_cls = max(shares, key=shares.get)
                top_share = shares[top_cls] / mass

        steps = {
            "step1_gain": bool(m1[0] * 100 >= thr_gain and m1[1] > 0),
            "step2_keep": bool(m2[0] * 100 >= -thr_keep and m2[1] > keep_ci),
            "step3_quality": bool(m3[0] * 100 >= thr_q and m3[1] > 0),
            "step4_not_single_class": bool(top_share < 0.60),
        }
        admitted = all(steps.values())
        verdict = ("training candidate" if admitted else
                   ("not proven superior to fallback (step 3 failed)"
                    if not steps["step3_quality"] else "rejected (other steps failed)"))
        results["interventions"][name] = {
            "coverage@0.5": {"overall": float(cov(iou, 0.5).mean()),
                             "lost": float(cov(iou[lost_m], 0.5).mean()),
                             "kept": float(cov(iou[kept_m], 0.5).mean())},
            "coverage@0.75_lost": float(cov(iou[lost_m], 0.75).mean()),
            "delta_vs_L0@0.5_overall_pp": {"mean": m1[0] * 100, "ci_lo": m1[1] * 100,
                                           "ci_hi": m1[2] * 100},
            "delta_vs_L0@0.5_kept_pp": {"mean": m2[0] * 100, "ci_lo": m2[1] * 100,
                                        "ci_hi": m2[2] * 100},
            "delta_vs_fallback@0.75_lost_pp": {"mean": m3[0] * 100, "ci_lo": m3[1] * 100,
                                               "ci_hi": m3[2] * 100},
            "top_positive_class": top_cls, "top_positive_class_share": top_share,
            "steps": steps, "admitted": bool(admitted), "verdict": verdict,
        }
        print(f"[{name}] cov@0.5 overall={cov(iou,0.5).mean():.4f} "
              f"lost={cov(iou[lost_m],0.5).mean():.4f} kept={cov(iou[kept_m],0.5).mean():.4f} "
              f"| d_overall={m1[0]*100:+.3f}pp [{m1[1]*100:+.3f},{m1[2]*100:+.3f}] "
              f"d_kept={m2[0]*100:+.3f}pp d_lost75={m3[0]*100:+.3f}pp "
              f"[{m3[1]*100:+.3f},{m3[2]*100:+.3f}] admitted={admitted}")

    # ------------------------------------------------------------------
    # C01: fgl (raw) vs diagnostic (matched) target fidelity
    # ------------------------------------------------------------------
    gtm, swapped = match_gt(pre, gt)
    tw_d, th_d = mode_targets(pre, gtm)
    tw_f, th_f = fgl_mode_targets(pre, gt)
    c01 = {
        "swap_rate": float(swapped.mean()),
        "median_abs_mode_diff_w": float(np.median(np.abs(tw_d - tw_f))),
        "median_abs_mode_diff_h": float(np.median(np.abs(th_d - th_f))),
        "frac_rows_with_mode_diff_gt_0.5": float(
            (np.abs(tw_d - tw_f) > 0.5).mean()),
        "note": "fgl semantics = training target (raw GT representation, no matching); "
                "diagnostic = matched representation. Difference is a diagnostic fact (C01).",
    }
    results["c01_fgl_vs_diagnostic"] = c01
    print(f"C01: swap_rate={c01['swap_rate']:.4f} median|dmode_w|={c01['median_abs_mode_diff_w']:.4f}")

    save_json(results, "v5_metrics.json")

    # ---------------- forest plot ----------------
    fig, ax = plt.subplots(figsize=(10, 5.5))
    y = 0
    ylabels = []
    for name, r in results["interventions"].items():
        for key, lab in (("delta_vs_L0@0.5_overall_pp", "dCov@0.5 overall vs L0"),
                         ("delta_vs_L0@0.5_kept_pp", "dCov@0.5 kept vs L0"),
                         ("delta_vs_fallback@0.75_lost_pp", "dCov@0.75 lost vs fallback")):
            d = r[key]
            ax.errorbar(d["mean"], y, xerr=[[d["mean"] - d["ci_lo"]], [d["ci_hi"] - d["mean"]]],
                        fmt="o", capsize=4, color="tab:blue" if d["mean"] >= 0 else "tab:red")
            ylabels.append(f"{name}: {lab}")
            y += 1
    ax.axvline(0, color="k", ls="--", lw=0.8)
    ax.axvline(1.0, color="green", ls=":", lw=0.8)
    ax.axvline(-2.0, color="orange", ls=":", lw=0.8)
    ax.set_yticks(range(y), ylabels, fontsize=8)
    ax.set_xlabel("mean delta, percentage points (95% cluster bootstrap CI)")
    ax.set_title("V5  intervention deltas (protocol A; green=+1pp gain/quality, orange=-2pp kept floor)")
    ax.grid(alpha=0.3, axis="x")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "v5_forest.png", dpi=150)
    plt.close(fig)

    print("V5 done")


if __name__ == "__main__":
    main()
