"""V5: head-input interventions under protocol A (plan v1.3 section 6).

Correction round after the code review 20261120_0929 (docs/reviews) and the
correction spec docs/engineering/20261120_1050_L0诊断编码审核I01-I08修正规格.md:

  I01  Unified GT geometry.  EVERY IoU / coverage number in this script goes
       through ``common.iou_boxes_vs_quads(box, gt_corners)`` -- the ORIGINAL
       DOTA quadrilateral in pixels.  No rectangle rebuilt from ``gt_box`` is
       ever used for IoU.  The recomputed L0 / pre IoU are compared against the
       collection-time ``il`` / ``ip`` and the fixed row mapping is saved as
       ``row_idx`` in ``v5_iou.npz``.
  I02  I1 amplitude units.  ``sigma = 0.0771728`` (median per-dim std of train
       head_in).  Sensitivity ``s_raw = mean(dmode / (2*t05))`` with
       ``t05 = 0.5*sigma``; its unit is mode / RAW feature length, and
       ``s_per_t = s_raw * sigma`` (mode / sigma).  The PRIMARY fit set is the
       frozen protocol: median over TRAIN LOST rows of (target - head0 mode).
       ``a_raw = err/s_raw``, ``a_sigma_uncapped = a_raw/sigma``,
       ``a_sigma = clip(a_sigma_uncapped, -10, +10)``; the applied shift is
       ``a_sigma * sigma * u``.  The secondary fit (train pre-covered) and the
       uncapped variant are exploratory post-hoc only and never enter admission.
  I03  Admission via ``common.admission_decision`` in pp units (kept CI guard
       ``ci_lo_pp > -2.0``); step 4 uses ``common.positive_mass_share`` over
       size / aspect / class groups (n >= 20, max share < 0.60).
  I07  Self-contained outputs: v5_metrics.json, v5_iou.npz, v5_forest.png,
       v5_groups.json, v5_group_deltas.png.  No dependency on v_extra.py / any
       out/ patch script; C01 is not computed here.

Protocol A: fixed original pre box, target, angle offset and decode basis; only
head_input is modified: head0(h') -> softmax @ project -> dist4,
dist5 = [dist4, original deta_theta], box = distance2bbox_obb(pre, dist5, 4.0).

Interventions (all parameters fitted on TRAIN):
  I1_readout_shift   : h' = h + a_w*sigma*u_rw + a_h*sigma*u_rh   (capped, primary)
  I2_l2_normalize    : h' = h * c / ||h||, c = median ||h|| (train pre-covered)
  I3_zero_topk16     : zero the 16 channels with largest mean |d(mode_w+mode_h)/dh|
                       (estimated on 2000 train lost rows, seed 20261119)

fallback (C02 GT-conditioned oracle): lost rows -> original pre, kept rows ->
original L0.  It is NOT a deployable patch; step-3 failure only means "not
proven superior to fallback" (never "equivalent").

Admission (frozen, plan 6.5):
  step1: mean dCov@0.5 (pre-covered, vs L0) >= +1.0pp and CI lower > 0
  step2: mean dCov@0.5 (kept, vs L0) >= -1.0pp and CI lower > -2.0pp
  step3: mean dCov@0.75 (original lost, vs fallback) >= +1.0pp and CI lower > 0
  step4: max single-group share of positive overall mass < 0.60 (size/aspect/class)
"""
from __future__ import annotations

import time

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common import (  # noqa: E402
    OUT_DIR, load_frozen_config, load_train, load_val_unified, make_sets,
    match_gt, mode_targets, cluster_bootstrap_mean, orig_ids, save_json,
    load_model_heads, iou_boxes_vs_quads, positive_mass_share,
    admission_decision, gt_geometry,
)
from engine.deim.dfine_utils import distance2bbox_obb  # noqa: E402

SEED = 20261119
N_ITER = 2000
CAP_SIGMA = 10.0          # |a_sigma| cap (sigma units), frozen
SENS_SUBSET = 4000        # central-difference rows (train pre-covered)
I3_SUBSET = 2000          # gradient-estimation rows (train lost)
DEVICE = "cuda:0"
CHUNK = 32768             # head forward chunk size (shared GPU)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def cov(iou, thr: float) -> np.ndarray:
    return (np.asarray(iou, dtype=np.float64) >= thr).astype(np.float64)


def bin_idx(values, edges) -> np.ndarray:
    edges = np.asarray(edges, dtype=np.float64)
    v = np.asarray(values, dtype=np.float64)
    return np.clip(np.searchsorted(edges, v, side="right") - 1, 0, len(edges) - 2)


def _fmt_edge(v: float) -> str:
    v = float(v)
    return str(int(round(v))) if abs(v - round(v)) < 1e-9 else f"{v:g}"


def bin_labels(edges) -> list[str]:
    edges = np.asarray(edges, dtype=np.float64)
    out = []
    for i in range(len(edges) - 1):
        a, b = edges[i], edges[i + 1]
        out.append(f">={_fmt_edge(a)}" if b >= 1e8 else f"[{_fmt_edge(a)},{_fmt_edge(b)})")
    return out


def head_d4_np(head0, project, h_rows: np.ndarray) -> np.ndarray:
    """head0(h) -> softmax(logits) @ project -> dist4 [N,4] (no grad, chunked)."""
    outs = []
    for s in range(0, len(h_rows), CHUNK):
        x = torch.tensor(np.asarray(h_rows[s:s + CHUNK], dtype=np.float32), device=DEVICE)
        with torch.no_grad():
            logits = head0(x).reshape(-1, 4, 33)
            outs.append((torch.softmax(logits, -1) @ project).cpu().numpy())
    return np.concatenate(outs, axis=0) if outs else np.zeros((0, 4), np.float32)


def modes_from_d4(d4: np.ndarray):
    return d4[:, 0] + d4[:, 2], d4[:, 1] + d4[:, 3]


def fit_amplitude(err_w_med: float, err_h_med: float, s_raw_w: float,
                  s_raw_h: float, sigma: float) -> dict:
    """I1 amplitude fit in explicit units (I02).

    err_*   : mode units
    s_raw_* : mode / raw feature length
    a_raw_* : raw feature length
    a_sigma*: raw feature length / sigma  (= sigma units)
    """
    a_raw_w = err_w_med / s_raw_w if abs(s_raw_w) > 1e-12 else 0.0
    a_raw_h = err_h_med / s_raw_h if abs(s_raw_h) > 1e-12 else 0.0
    a_unc_w = a_raw_w / sigma
    a_unc_h = a_raw_h / sigma
    a_w = float(np.clip(a_unc_w, -CAP_SIGMA, CAP_SIGMA))
    a_h = float(np.clip(a_unc_h, -CAP_SIGMA, CAP_SIGMA))
    return {
        "median_err_w": float(err_w_med),
        "median_err_h": float(err_h_med),
        "a_raw_w": float(a_raw_w),
        "a_raw_h": float(a_raw_h),
        "a_sigma_uncapped_w": float(a_unc_w),
        "a_sigma_uncapped_h": float(a_unc_h),
        "a_sigma_w": a_w,
        "a_sigma_h": a_h,
        "cap_binding_w": bool(abs(a_unc_w) > CAP_SIGMA),
        "cap_binding_h": bool(abs(a_unc_h) > CAP_SIGMA),
        "applied_shift_raw_len_w": float(a_w * sigma),
        "applied_shift_raw_len_h": float(a_h * sigma),
    }


def i1_shift(a_sigma_w: float, a_sigma_h: float, sigma: float,
             u_rw: np.ndarray, u_rh: np.ndarray) -> np.ndarray:
    """h' - h in raw feature-length units: a_w*sigma*u_rw + a_h*sigma*u_rh."""
    return (a_sigma_w * sigma * u_rw + a_sigma_h * sigma * u_rh).astype(np.float32)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    t0 = time.time()
    cfg = load_frozen_config()
    v5c = cfg["v5"]
    v1c = cfg["v1"]
    thr_pp = {
        "delta_gain_pp": float(v5c["thresholds"]["delta_gain_pp"]),
        "delta_keep_pp": float(v5c["thresholds"]["delta_keep_pp"]),
        "kept_ci_lower_pp": float(v5c["thresholds"]["kept_ci_lower_pp"]),
        "delta_quality_pp": float(v5c["thresholds"]["delta_quality_pp"]),
    }
    min_group_n = int(v1c["min_bin_n"])
    short_edges = np.asarray(v1c["short_bins_px"], dtype=np.float64)
    aspect_edges = np.asarray(v1c["aspect_bins"], dtype=np.float64)
    short_labels = bin_labels(short_edges)
    aspect_labels = bin_labels(aspect_edges)

    # ==================================================================
    # 1. TRAIN: fit all intervention parameters (frozen before val)
    # ==================================================================
    tr = load_train()
    trs = make_sets(tr)
    mtr = trs["pre"]
    lost_tr = trs["lost"][mtr]          # mask over train pre-covered rows
    htr = tr["head_in"][mtr].astype(np.float32)
    pre_tr = tr["pre_box"][mtr]
    gtm_tr, _ = match_gt(pre_tr, tr["gt_box"][mtr])
    tw_tr, th_tr = mode_targets(pre_tr, gtm_tr)
    n_train_pre, n_train_lost = int(mtr.sum()), int(trs["lost"].sum())
    n_train_kept = int(trs["kept"].sum())

    head0, project, reg_scale = load_model_heads(device=DEVICE)
    print(f"train: pre-covered={n_train_pre} lost={n_train_lost} kept={n_train_kept}; "
          f"reg_scale={reg_scale}; project[:4]={project[:4].tolist()}")

    # sigma: median over dims of per-dim std(train head_in)  (V3/V5 shared value)
    sigma = float(np.median(np.std(tr["head_in"], axis=0)))

    # head0 output modes on train pre-covered rows
    mw0_tr, mh0_tr = modes_from_d4(head_d4_np(head0, project, htr))
    err_w = tw_tr - mw0_tr
    err_h = th_tr - mh0_tr

    # readout directions (preset directions, same construction as V3: last-layer
    # bin-weight mean); they are a pre-registered perturbation, NOT the head's
    # "true mode readout direction".
    W = head0.layers[-1].weight.detach().cpu().numpy().reshape(4, 33, 256)
    u_rw = W[0].mean(0) + W[2].mean(0)
    u_rw = u_rw / np.linalg.norm(u_rw)
    u_rh = W[1].mean(0) + W[3].mean(0)
    u_rh = u_rh / np.linalg.norm(u_rh)

    rng = np.random.default_rng(SEED)

    # ---- I1 sensitivity (central difference at t = ±0.5 sigma) -------------
    sub = rng.choice(len(htr), size=SENS_SUBSET, replace=False)
    hsub = htr[sub]
    t05 = 0.5 * sigma
    mw_p, _ = modes_from_d4(head_d4_np(head0, project, hsub + t05 * u_rw))
    mw_m, _ = modes_from_d4(head_d4_np(head0, project, hsub - t05 * u_rw))
    s_raw_w = float(((mw_p - mw_m) / (2.0 * t05)).mean())
    _, mh_p = modes_from_d4(head_d4_np(head0, project, hsub + t05 * u_rh))
    _, mh_m = modes_from_d4(head_d4_np(head0, project, hsub - t05 * u_rh))
    s_raw_h = float(((mh_p - mh_m) / (2.0 * t05)).mean())
    s_per_t_w = float(s_raw_w * sigma)
    s_per_t_h = float(s_raw_h * sigma)

    # ---- I1 PRIMARY fit: frozen protocol = train LOST median error ----------
    err_w_lost = float(np.median(err_w[lost_tr]))
    err_h_lost = float(np.median(err_h[lost_tr]))
    i1_primary = fit_amplitude(err_w_lost, err_h_lost, s_raw_w, s_raw_h, sigma)

    # ---- I1 secondary fit (post-hoc sensitivity only, NOT admitted) --------
    err_w_pre = float(np.median(err_w))
    err_h_pre = float(np.median(err_h))
    i1_secondary = fit_amplitude(err_w_pre, err_h_pre, s_raw_w, s_raw_h, sigma)

    # ---- I2 parameter ------------------------------------------------------
    c_norm = float(np.median(np.linalg.norm(htr, axis=1)))

    # ---- I3 parameter: top-16 channels by mean |grad| on train lost --------
    hl = tr["head_in"][trs["lost"]].astype(np.float32)
    idx3 = rng.choice(len(hl), size=min(I3_SUBSET, len(hl)), replace=False)
    x3 = torch.tensor(hl[idx3], dtype=torch.float32, device=DEVICE, requires_grad=True)
    logits3 = head0(x3).reshape(-1, 4, 33)
    d43 = torch.softmax(logits3, -1) @ project
    loss3 = (d43[:, 0] + d43[:, 2] + d43[:, 1] + d43[:, 3]).mean()
    loss3.backward()
    grad = x3.grad.detach().cpu().numpy()
    topk = np.argsort(-np.abs(grad).mean(0))[:16]

    print(f"I1: sigma={sigma:.8f} (mode/raw-length units: s_raw_w={s_raw_w:.6e} "
          f"s_raw_h={s_raw_h:.6e}; per-sigma: s_per_t_w={s_per_t_w:.6e} "
          f"s_per_t_h={s_per_t_h:.6e})")
    print(f"I1 primary (train lost): err_w={err_w_lost:+.4f} err_h={err_h_lost:+.4f} "
          f"-> a_raw_w={i1_primary['a_raw_w']:+.2f} a_raw_h={i1_primary['a_raw_h']:+.2f} "
          f"a_sigma_unc_w={i1_primary['a_sigma_uncapped_w']:+.2f} "
          f"a_sigma_unc_h={i1_primary['a_sigma_uncapped_h']:+.2f} "
          f"-> a_sigma=({i1_primary['a_sigma_w']:+.2f},{i1_primary['a_sigma_h']:+.2f}) "
          f"cap_binding=({i1_primary['cap_binding_w']},{i1_primary['cap_binding_h']})")
    print(f"I2: median ||h|| = {c_norm:.4f}; I3 top-16 channels: {topk.tolist()}")

    # ==================================================================
    # 2. VAL: evaluation on the single source of truth, fixed row mapping
    # ==================================================================
    va = load_val_unified()
    vas = make_sets(va)
    pre_mask = vas["pre"]
    idx = np.where(pre_mask)[0]                    # fixed row mapping (saved)
    N = len(idx)
    gt_corners = va["gt_corners"][pre_mask].reshape(-1, 4, 2).astype(np.float64)
    il_saved = va["il"][pre_mask].astype(np.float64)
    ip_saved = va["ip"][pre_mask].astype(np.float64)
    l0_box = va["l0_box"][pre_mask]
    pre_box = va["pre_box"][pre_mask]
    deta = va["distance"][pre_mask][:, 4]
    h = va["head_in"][pre_mask].astype(np.float32)
    lost_m = np.asarray(vas["lost"][idx], dtype=bool)
    kept_m = np.asarray(vas["kept"][idx], dtype=bool)
    groups = orig_ids(va["patch"])[idx]
    cls_va = np.asarray(va["cls"])[idx]
    print(f"val pre-covered rows: {N} (lost {int(lost_m.sum())}, kept {int(kept_m.sum())})")

    # I01: single geometry gate -- original GT quads for every IoU.
    iou_l0 = iou_boxes_vs_quads(l0_box, gt_corners)
    iou_pre = iou_boxes_vs_quads(pre_box, gt_corners)
    fallback = np.where(lost_m, iou_pre, iou_l0)   # C02 GT-conditioned oracle

    d_l0 = float(np.max(np.abs(iou_l0 - il_saved)))
    d_pre = float(np.max(np.abs(iou_pre - ip_saved)))
    flips_l0 = int(((iou_l0 >= 0.5) != (il_saved >= 0.5)).sum())
    flips_pre = int(((iou_pre >= 0.5) != (ip_saved >= 0.5)).sum())
    baseline_restore = {
        "max_abs_diff_l0_vs_saved_il": d_l0,
        "max_abs_diff_pre_vs_saved_ip": d_pre,
        "cov_flips_l0_05": flips_l0,
        "cov_flips_pre_05": flips_pre,
        "require_max_abs_diff_le_1e-5": bool(d_l0 <= 1e-5 and d_pre <= 1e-5),
        "require_zero_flips": bool(flips_l0 == 0 and flips_pre == 0),
        "saved_baseline": "out/dota_study/l0_vis/l0_vis_val_full.npz il/ip (collection-time, original gt_corners)",
        "recomputed_baseline": "iou_boxes_vs_quads(l0_box/pre_box, gt_corners) in v5_iou.npz",
        "note": "recomputed (unified-geometry) values are authoritative for all V5 metrics",
    }
    print(f"baseline_restore: max|d_l0|={d_l0:.3e} max|d_pre|={d_pre:.3e} "
          f"flips_l0@0.5={flips_l0} flips_pre@0.5={flips_pre}")

    # ---- head0 decode on val (protocol A) ----------------------------------
    def decode(d4: np.ndarray):
        d5 = np.concatenate([d4, deta[:, None]], axis=1)
        box = distance2bbox_obb(torch.tensor(pre_box, dtype=torch.float32),
                                torch.tensor(d5, dtype=torch.float32),
                                reg_scale).numpy()
        return box, iou_boxes_vs_quads(box, gt_corners)

    # L0 decode consistency check (decode path itself): head0(head_in) -> l0 box
    d4_l0 = head_d4_np(head0, project, h)
    box_l0_dec, iou_l0_dec = decode(d4_l0)
    decode_check = {
        "max_abs_diff_decoded_l0_box_vs_npz_l0_box": float(
            np.max(np.abs(box_l0_dec - l0_box))),
        "max_abs_diff_decoded_l0_iou_vs_recomputed_iou_l0": float(
            np.max(np.abs(iou_l0_dec - iou_l0))),
        "cov_flips_decoded_l0_vs_recomputed_l0_05": int(
            ((iou_l0_dec >= 0.5) != (iou_l0 >= 0.5)).sum()),
        "note": "decode = head0->softmax@project->dist4, dist5=[dist4, deta], "
                "distance2bbox_obb(pre, dist5, 4.0); confirms the intervention "
                "decode path reproduces L0 (not a metric input)",
    }
    print(f"L0 decode check: max|box diff|={decode_check['max_abs_diff_decoded_l0_box_vs_npz_l0_box']:.2e} "
          f"max|iou diff|={decode_check['max_abs_diff_decoded_l0_iou_vs_recomputed_iou_l0']:.2e} "
          f"flips={decode_check['cov_flips_decoded_l0_vs_recomputed_l0_05']}")
    mw_l0, mh_l0 = modes_from_d4(d4_l0)

    # ---- intervention feature vectors (all from train-fitted parameters) ---
    h_i1 = (h + i1_shift(i1_primary["a_sigma_w"], i1_primary["a_sigma_h"],
                         sigma, u_rw, u_rh)).astype(np.float32)
    h_i1_unc = (h + i1_shift(i1_primary["a_sigma_uncapped_w"],
                             i1_primary["a_sigma_uncapped_h"],
                             sigma, u_rw, u_rh)).astype(np.float32)
    h_i1_sec = (h + i1_shift(i1_secondary["a_sigma_w"], i1_secondary["a_sigma_h"],
                             sigma, u_rw, u_rh)).astype(np.float32)
    hnorm = np.linalg.norm(h, axis=1, keepdims=True)
    hnorm[hnorm < 1e-9] = 1.0
    h_i2 = (h * (c_norm / hnorm)).astype(np.float32)
    h_i3 = h.copy()
    h_i3[:, topk] = 0.0

    d4_i1 = head_d4_np(head0, project, h_i1)
    d4_i1_unc = head_d4_np(head0, project, h_i1_unc)
    d4_i2 = head_d4_np(head0, project, h_i2)
    d4_i3 = head_d4_np(head0, project, h_i3)

    _, iou_i1 = decode(d4_i1)
    _, iou_i1_unc = decode(d4_i1_unc)
    _, iou_i2 = decode(d4_i2)
    _, iou_i3 = decode(d4_i3)
    # secondary capped fit == primary capped fit when both dims hit the cap
    i1_secondary_identical = bool(np.allclose(
        h_i1_sec, h_i1, rtol=0, atol=0))
    if i1_secondary_identical:
        iou_i1_sec = iou_i1.copy()
    else:
        _, iou_i1_sec = decode(head_d4_np(head0, project, h_i1_sec))

    # I1 achieved mode change on val (head0 output mean shift, per dimension)
    mw_i1, mh_i1 = modes_from_d4(d4_i1)
    mw_i1_unc, mh_i1_unc = modes_from_d4(d4_i1_unc)
    achieved = {
        "w": float(np.mean(mw_i1) - np.mean(mw_l0)),
        "h": float(np.mean(mh_i1) - np.mean(mh_l0)),
    }
    achieved_unc = {
        "w": float(np.mean(mw_i1_unc) - np.mean(mw_l0)),
        "h": float(np.mean(mh_i1_unc) - np.mean(mh_l0)),
    }
    # I1 single-direction probes (diagnostic only): the applied I1 shift is the
    # SUM of the two directions, so the joint response need not be additive.
    d4_i1_wonly = head_d4_np(head0, project, (h + i1_shift(
        i1_primary["a_sigma_w"], 0.0, sigma, u_rw, u_rh)).astype(np.float32))
    d4_i1_honly = head_d4_np(head0, project, (h + i1_shift(
        0.0, i1_primary["a_sigma_h"], sigma, u_rw, u_rh)).astype(np.float32))
    mw_i1_w, mh_i1_w = modes_from_d4(d4_i1_wonly)
    mw_i1_h, mh_i1_h = modes_from_d4(d4_i1_honly)
    achieved_single_dir = {
        "u_rw_only": {
            "a_sigma_w": i1_primary["a_sigma_w"],
            "achieved_mode_change_w": float(np.mean(mw_i1_w) - np.mean(mw_l0)),
            "achieved_mode_change_h": float(np.mean(mh_i1_w) - np.mean(mh_l0)),
        },
        "u_rh_only": {
            "a_sigma_h": i1_primary["a_sigma_h"],
            "achieved_mode_change_w": float(np.mean(mw_i1_h) - np.mean(mw_l0)),
            "achieved_mode_change_h": float(np.mean(mh_i1_h) - np.mean(mh_l0)),
        },
        "note": "single-direction response to the same 10-sigma displacement; "
                "the applied I1 shift is u_rw AND u_rh together, so these "
                "diagnostic values are not additive with the joint response",
    }
    # local per-direction linear extrapolation (the quantity the spec's
    # 'achievable ~0.02 (h) / ~2e-4 (w)' refers to)
    lin_w = i1_primary["a_sigma_w"] * s_per_t_w
    lin_h = i1_primary["a_sigma_h"] * s_per_t_h

    # ==================================================================
    # 3. Metrics, CIs, step-4 groups and admission
    # ==================================================================
    def paired_pp(delta: np.ndarray, g) -> dict:
        point, lo, hi, _ = cluster_bootstrap_mean(delta, g, n_iter=N_ITER,
                                                  seed=SEED, ci=0.95)
        return {"mean": float(point) * 100.0, "ci_lo": float(lo) * 100.0,
                "ci_hi": float(hi) * 100.0,
                "unit": "percentage points (x100 vs coverage ratio)"}

    # step-4 group masks (size = GT short side px, aspect = GT aspect, class)
    gtm_va, _ = match_gt(va["pre_box"], va["gt_box"])
    short_va, aspect_va = gt_geometry(gtm_va)
    short_p = short_va[pre_mask]
    aspect_p = aspect_va[pre_mask]
    short_codes = bin_idx(short_p, short_edges)
    aspect_codes = bin_idx(aspect_p, aspect_edges)
    group_masks: dict[str, dict] = {"size_short_px": {}, "aspect": {}, "class": {}}
    for i, lab in enumerate(short_labels):
        group_masks["size_short_px"][lab] = (short_codes == i)
    for i, lab in enumerate(aspect_labels):
        group_masks["aspect"][lab] = (aspect_codes == i)
    for c in np.unique(cls_va):
        group_masks["class"][str(c)] = (cls_va == c)

    def group_delta_table(iou: np.ndarray) -> dict:
        table = {}
        for gname, masks in group_masks.items():
            rows = {}
            for lab, m in masks.items():
                m = np.asarray(m, dtype=bool)
                n = int(m.sum())
                if n < min_group_n:
                    continue
                ml = m & lost_m
                rows[lab] = {
                    "n": n,
                    "n_lost": int(ml.sum()),
                    "d_cov05_pp": float(cov(iou[m], 0.5).mean()
                                        - cov(iou_l0[m], 0.5).mean()) * 100.0,
                    "d_cov075_lost_pp": (
                        float(cov(iou[ml], 0.75).mean()
                              - cov(fallback[ml], 0.75).mean()) * 100.0
                        if ml.any() else None),
                }
            table[gname] = rows
        return table

    def eval_intervention(iou: np.ndarray, name: str) -> dict:
        d_overall = cov(iou, 0.5) - cov(iou_l0, 0.5)
        d_kept = cov(iou[kept_m], 0.5) - cov(iou_l0[kept_m], 0.5)
        d_lost75 = cov(iou[lost_m], 0.75) - cov(fallback[lost_m], 0.75)
        m1 = paired_pp(d_overall, groups)
        m2 = paired_pp(d_kept, groups[kept_m])
        m3 = paired_pp(d_lost75, groups[lost_m])
        step4 = positive_mass_share(d_overall, group_masks, min_n=min_group_n)
        dec = admission_decision(m1, m2, m3,
                                 step4["max_single_group_share"], thr_pp)
        block = {
            "coverage@0.5": {
                "overall": float(cov(iou, 0.5).mean()),
                "lost": float(cov(iou[lost_m], 0.5).mean()),
                "kept": float(cov(iou[kept_m], 0.5).mean()),
            },
            "coverage@0.75": {
                "overall": float(cov(iou, 0.75).mean()),
                "lost": float(cov(iou[lost_m], 0.75).mean()),
                "kept": float(cov(iou[kept_m], 0.75).mean()),
            },
            "coverage@0.75_lost": float(cov(iou[lost_m], 0.75).mean()),
            "delta_vs_L0@0.5_overall_pp": m1,
            "delta_vs_L0@0.5_kept_pp": m2,
            "delta_vs_fallback@0.75_lost_pp": m3,
            "n_positive_overall": int((d_overall > 0).sum()),
            "n_negative_overall": int((d_overall < 0).sum()),
            "step4_detail": {
                "rule": "max single-group share of positive overall dCov@0.5 mass "
                        "< 0.60 over size/aspect/class groups with n >= "
                        f"{min_group_n}",
                "max_single_group_share": step4["max_single_group_share"],
                "max_single_group": step4["max_single_group"],
                "positive_mass": step4["positive_mass"],
                "groups": step4["groups"],
            },
            "steps": dec["steps"],
            "admitted": bool(dec["admitted"]),
            "verdict": dec["verdict"],
        }
        print(f"[{name}] cov@0.5 overall={block['coverage@0.5']['overall']:.4f} "
              f"lost={block['coverage@0.5']['lost']:.4f} kept={block['coverage@0.5']['kept']:.4f} "
              f"| d_overall={m1['mean']:+.3f}pp [{m1['ci_lo']:+.3f},{m1['ci_hi']:+.3f}] "
              f"d_kept={m2['mean']:+.3f}pp d_lost75={m3['mean']:+.3f}pp "
              f"[{m3['ci_lo']:+.3f},{m3['ci_hi']:+.3f}] "
              f"step4_max={step4['max_single_group_share']} "
              f"steps={dec['steps']} admitted={dec['admitted']}")
        return block

    main_ious = {
        "I1_readout_shift": iou_i1,
        "I2_l2_normalize": iou_i2,
        "I3_zero_topk16": iou_i3,
    }
    interventions = {name: eval_intervention(iou, name)
                     for name, iou in main_ious.items()}

    # ---- exploratory post-hoc variants (never enter admission) -------------
    def posthoc_block(iou: np.ndarray, note: str) -> dict:
        d_overall = cov(iou, 0.5) - cov(iou_l0, 0.5)
        d_kept = cov(iou[kept_m], 0.5) - cov(iou_l0[kept_m], 0.5)
        d_lost75 = cov(iou[lost_m], 0.75) - cov(fallback[lost_m], 0.75)
        return {
            "exploratory_post_hoc": True,
            "enters_admission": False,
            "delta_vs_L0@0.5_overall_pp": paired_pp(d_overall, groups),
            "delta_vs_L0@0.5_kept_pp": paired_pp(d_kept, groups[kept_m]),
            "delta_vs_fallback@0.75_lost_pp": paired_pp(d_lost75, groups[lost_m]),
            "coverage@0.5": {
                "overall": float(cov(iou, 0.5).mean()),
                "lost": float(cov(iou[lost_m], 0.5).mean()),
                "kept": float(cov(iou[kept_m], 0.5).mean()),
            },
            "coverage@0.75_lost": float(cov(iou[lost_m], 0.75).mean()),
            "note": note,
        }

    exploratory = {
        "I1_uncapped_posthoc": posthoc_block(
            iou_i1_unc,
            "I1 with the UNCAPPED coefficients of the primary fit "
            "(a_sigma_uncapped = a_raw/sigma); far outside the local linear "
            "regime -- reported for completeness only."),
        "I1_secondary_fit_posthoc": posthoc_block(
            iou_i1_sec,
            "I1 fitted on train PRE-COVERED median error (post-hoc sensitivity "
            "set; the frozen protocol is train lost). Both dims hit the +/-10 "
            "sigma cap, so the applied capped shift is identical to the primary "
            "fit."),
    }
    exploratory["I1_secondary_fit_posthoc"]["applied_shift_identical_to_primary"] = \
        bool(i1_secondary_identical)

    # ==================================================================
    # 4. Assemble JSON
    # ==================================================================
    results = {
        "meta": {
            "script": "tools/analysis/dota_study/l0_vis/v5_intervention.py",
            "revision": "2026-11-20 correction round (review 20261120_0929: "
                        "I01 unified GT geometry, I02 I1 units, I03 pp admission, "
                        "I07 self-contained outputs)",
            "plan": "docs/engineering/20261119_1610_L0_output可视化诊断方案.md (v1.3)",
            "spec": "docs/engineering/20261120_1050_L0诊断编码审核I01-I08修正规格.md section 3",
            "seed": SEED, "bootstrap_n_iter": N_ITER, "bootstrap_ci": 0.95,
            "bootstrap_unit": "original image id (patch[:5])",
            "point_estimate_rule": "mean of per-row paired delta on the original "
                                   "sample (seed/n_iter independent)",
            "geometry": "all IoU/coverage = common.iou_boxes_vs_quads(box, "
                        "gt_corners_px): predicted box quad vs ORIGINAL GT quad; "
                        "no rectangle rebuilt from gt_box",
            "row_mapping": "pre-covered rows in NPZ order; row_idx saved in v5_iou.npz",
            "n_rows": N,
            "n_lost": int(lost_m.sum()), "n_kept": int(kept_m.sum()),
            "n_train_pre_covered": n_train_pre,
            "n_train_lost": n_train_lost, "n_train_kept": n_train_kept,
            "decode": "protocol A: head0(h')->softmax@project->dist4; "
                      "dist5=[dist4, original deta_theta]; "
                      "box=distance2bbox_obb(pre_phys, dist5, 4.0)",
            "fallback": "C02 GT-conditioned oracle: lost -> original pre, "
                        "kept -> original L0; NOT a deployable patch",
        },
        "baseline_restore": baseline_restore,
        "decode_check": decode_check,
        "baseline_coverage": {
            "L0@0.5_overall": float(cov(iou_l0, 0.5).mean()),
            "L0@0.5_lost": float(cov(iou_l0[lost_m], 0.5).mean()),
            "L0@0.5_kept": float(cov(iou_l0[kept_m], 0.5).mean()),
            "L0@0.75_overall": float(cov(iou_l0, 0.75).mean()),
            "L0@0.75_lost": float(cov(iou_l0[lost_m], 0.75).mean()),
            "L0@0.75_kept": float(cov(iou_l0[kept_m], 0.75).mean()),
            "pre@0.5_overall": float(cov(iou_pre, 0.5).mean()),
            "pre@0.75_lost": float(cov(iou_pre[lost_m], 0.75).mean()),
            "fallback@0.5_overall": float(cov(fallback, 0.5).mean()),
            "fallback@0.75_lost": float(cov(fallback[lost_m], 0.75).mean()),
        },
        "fitted_params": {
            "sigma": sigma,
            "sigma_definition": "median over the 256 dims of per-dim std(train "
                                "head_in) (all 203,608 train rows)",
            "fit_set_primary": "train lost (frozen v5 protocol): "
                               "median_{train lost}(diagnostic target - head0 mode)",
            "fit_set_secondary_posthoc": "train pre-covered median error "
                                         "(exploratory_post_hoc; NOT admitted)",
            "fit_diagnostics": {
                "n_train_pre_covered": n_train_pre,
                "n_train_lost": n_train_lost,
                "n_train_kept": n_train_kept,
                "n_sensitivity_rows": int(SENS_SUBSET),
                "n_i3_gradient_rows": int(min(I3_SUBSET, len(hl))),
            },
            "sensitivity": {
                "t05": float(t05),
                "t05_definition": "0.5 * sigma (central difference at +/-0.5 sigma)",
                "s_raw_w": s_raw_w,
                "s_raw_h": s_raw_h,
                "unit": "mode / raw feature length",
                "s_per_t_w": s_per_t_w,
                "s_per_t_h": s_per_t_h,
                "s_per_t_unit": "mode / sigma (t units)",
                "s_per_t_rule": "s_per_t = s_raw * sigma",
                "readout_directions": {
                    "u_readout_w": "head0 last-layer W[d0].mean(0)+W[d2].mean(0), "
                                   "unit-normalized (preset direction, not the "
                                   "head's true mode readout)",
                    "u_readout_h": "head0 last-layer W[d1].mean(0)+W[d3].mean(0), "
                                   "unit-normalized (preset direction)",
                },
            },
            "s_raw_w": s_raw_w, "s_raw_h": s_raw_h,
            "s_per_t_w": s_per_t_w, "s_per_t_h": s_per_t_h,
            "cap_sigma_units": CAP_SIGMA,
            "i1_primary": i1_primary,
            "i1_secondary_posthoc": i1_secondary,
            "median_err_primary_w": i1_primary["median_err_w"],
            "median_err_primary_h": i1_primary["median_err_h"],
            "median_err_secondary_w": i1_secondary["median_err_w"],
            "median_err_secondary_h": i1_secondary["median_err_h"],
            "a_raw_w": i1_primary["a_raw_w"], "a_raw_h": i1_primary["a_raw_h"],
            "a_sigma_uncapped_w": i1_primary["a_sigma_uncapped_w"],
            "a_sigma_uncapped_h": i1_primary["a_sigma_uncapped_h"],
            "a_sigma_w": i1_primary["a_sigma_w"],
            "a_sigma_h": i1_primary["a_sigma_h"],
            "cap_binding_w": i1_primary["cap_binding_w"],
            "cap_binding_h": i1_primary["cap_binding_h"],
            "achieved_mode_change_w": achieved["w"],
            "achieved_mode_change_h": achieved["h"],
            "achieved_mode_change_definition": "joint I1 (u_rw AND u_rh shift): "
                                               "mean over val pre-covered rows of "
                                               "(head0 mode after I1 - head0 mode "
                                               "of L0), per dimension",
            "achieved_single_direction": achieved_single_dir,
            "linear_extrapolation_mode_change_w": float(lin_w),
            "linear_extrapolation_mode_change_h": float(lin_h),
            "linear_extrapolation_definition": "local per-direction approximation: "
                                                "a_sigma * s_per_t; this is the "
                                                "'achievable ~0.02 (h) / ~2e-4 (w) "
                                                "under the 10-sigma cap'",
            "corrected_fraction_w": (achieved["w"] / i1_primary["median_err_w"]
                                     if i1_primary["median_err_w"] != 0 else None),
            "corrected_fraction_h": (achieved["h"] / i1_primary["median_err_h"]
                                     if i1_primary["median_err_h"] != 0 else None),
            "corrected_fraction_definition": "achieved_mode_change / median_err "
                                             "(primary fit set)",
            "corrected_fraction_linear_extrapolation_w": (
                float(lin_w / i1_primary["median_err_w"])
                if i1_primary["median_err_w"] != 0 else None),
            "corrected_fraction_linear_extrapolation_h": (
                float(lin_h / i1_primary["median_err_h"])
                if i1_primary["median_err_h"] != 0 else None),
            "i1_uncapped_achieved_mode_change_w": achieved_unc["w"],
            "i1_uncapped_achieved_mode_change_h": achieved_unc["h"],
            "i2_norm": c_norm,
            "i3_channels": [int(v) for v in topk.tolist()],
            "i1_note": "with the 10-sigma cap the local per-direction linear "
                       "extrapolation of the achievable mode correction is about "
                       "0.0205 (h) and 2.1e-4 (w), far below the fitted median "
                       "errors (2.3448 / -4.6664); I1 is therefore a "
                       "LOW-AMPLITUDE probe and its result cannot be used to "
                       "claim the readout direction is ineffective.  The measured "
                       "joint achieved change is reported in "
                       "achieved_mode_change_* and the single-direction probes in "
                       "achieved_single_direction.",
        },
        "interventions": interventions,
        "exploratory_post_hoc": exploratory,
        "admission_thresholds_pp": thr_pp,
        "admission_rule": "common.admission_decision: step1 overall dCov@0.5 >= "
                          "delta_gain_pp & ci_lo>0; step2 kept dCov@0.5 >= "
                          "-delta_keep_pp & ci_lo_pp > kept_ci_lower_pp; step3 "
                          "lost dCov@0.75 vs fallback >= delta_quality_pp & "
                          "ci_lo>0; step4 max single-group positive-mass share "
                          "< 0.60; all deltas in pp",
    }

    elapsed = round(time.time() - t0, 1)
    save_json(results, "v5_metrics.json")

    # ==================================================================
    # 5. Row-level IoU artifact (verify_closure A1/A2/A3 input)
    # ==================================================================
    np.savez_compressed(
        OUT_DIR / "v5_iou.npz",
        row_idx=idx.astype(np.int64),
        iou_l0=iou_l0.astype(np.float64),
        iou_pre=iou_pre.astype(np.float64),
        fallback=fallback.astype(np.float64),
        I1_readout_shift=iou_i1.astype(np.float64),
        I1_uncapped_posthoc=iou_i1_unc.astype(np.float64),
        I2_l2_normalize=iou_i2.astype(np.float64),
        I3_zero_topk16=iou_i3.astype(np.float64),
    )
    print(f"saved {OUT_DIR / 'v5_iou.npz'} (row_idx + {len(main_ious)} interventions)")

    # ==================================================================
    # 6. Per-group tables (v5_groups.json) + group delta plot
    # ==================================================================
    groups_json = {
        "meta": {
            "script": "tools/analysis/dota_study/l0_vis/v5_intervention.py",
            "revision": "2026-11-20 correction round (I07: step-4 groups are "
                        "self-contained in this script)",
            "group_geometry": "diagnostic matched GT representation "
                              "(common.match_gt -> common.gt_geometry); "
                              "short = min(w,h) px, aspect = max/min",
            "min_group_n": min_group_n,
            "row_mapping": "pre-covered rows in NPZ order (v5_iou.npz:row_idx)",
            "deltas_unit": "percentage points",
        },
        "group_definitions": {
            "size_short_px": {"edges_px": [float(v) for v in short_edges],
                              "labels": short_labels},
            "aspect": {"edges": [float(v) for v in aspect_edges],
                       "labels": aspect_labels},
            "class": [str(c) for c in np.unique(cls_va)],
        },
        "baselines": {
            "L0@0.5_overall": float(cov(iou_l0, 0.5).mean()),
            "L0@0.75_overall": float(cov(iou_l0, 0.75).mean()),
            "fallback@0.75_lost": float(cov(fallback[lost_m], 0.75).mean()),
        },
        "interventions": {},
    }
    for name, block in interventions.items():
        iou = main_ious[name]
        groups_json["interventions"][name] = {
            "per_group": group_delta_table(iou),
            "positive_mass_share": block["step4_detail"],
            "max_single_group_share": block["step4_detail"]["max_single_group_share"],
        }
    save_json(groups_json, "v5_groups.json")

    fig, axes = plt.subplots(1, 3, figsize=(19, 4.8))
    for ax, gname in zip(axes, ("size_short_px", "aspect", "class")):
        labs = [lab for lab, rows in groups_json["interventions"]["I1_readout_shift"]
                ["per_group"][gname].items()]
        xx = np.arange(len(labs))
        for j, name in enumerate(main_ious):
            vals = [groups_json["interventions"][name]["per_group"][gname][lab]
                    ["d_cov05_pp"] for lab in labs]
            ax.bar(xx + (j - 1) * 0.26, vals, 0.26, label=name)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(xx, labs, rotation=40, ha="right", fontsize=7)
        ax.set_ylabel("dcoverage@0.5 vs L0 (pp)")
        ax.set_title(f"V5  per-{gname} delta (unified GT geometry)")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "v5_group_deltas.png", dpi=150)
    plt.close(fig)

    # ==================================================================
    # 7. Forest plot
    # ==================================================================
    fig, ax = plt.subplots(figsize=(10.5, 6))
    y, ylabels = 0, []
    for name, r in interventions.items():
        for key, lab in (("delta_vs_L0@0.5_overall_pp", "dCov@0.5 overall vs L0"),
                         ("delta_vs_L0@0.5_kept_pp", "dCov@0.5 kept vs L0"),
                         ("delta_vs_fallback@0.75_lost_pp",
                          "dCov@0.75 lost vs fallback")):
            d = r[key]
            ax.errorbar(d["mean"], y,
                        xerr=[[d["mean"] - d["ci_lo"]], [d["ci_hi"] - d["mean"]]],
                        fmt="o", capsize=4, ms=4,
                        color="tab:blue" if d["mean"] >= 0 else "tab:red")
            ylabels.append(f"{name}: {lab}")
            y += 1
    ax.axvline(0, color="k", ls="--", lw=0.8)
    ax.axvline(1.0, color="green", ls=":", lw=0.9)
    ax.axvline(-2.0, color="orange", ls=":", lw=0.9)
    ax.set_yticks(range(y), ylabels, fontsize=8)
    ax.set_xlabel("mean delta, percentage points (95% cluster bootstrap CI)")
    ax.set_title("V5  intervention deltas, unified GT geometry "
                 "(green=+1pp gain/quality, orange=-2pp kept floor)")
    ax.grid(alpha=0.3, axis="x")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "v5_forest.png", dpi=150)
    plt.close(fig)

    # ==================================================================
    # 8. Summary
    # ==================================================================
    print("\n=== V5 summary (unified GT geometry) ===")
    print(f"baseline_restore: max|d_l0|={d_l0:.3e} max|d_pre|={d_pre:.3e} "
          f"flips=({flips_l0},{flips_pre})")
    print(f"I1: s_raw=(w {s_raw_w:.6e}, h {s_raw_h:.6e}) mode/raw-length; "
          f"s_per_t=(w {s_per_t_w:.6e}, h {s_per_t_h:.6e})")
    print(f"I1 primary: a_sigma_uncapped=({i1_primary['a_sigma_uncapped_w']:.3f}, "
          f"{i1_primary['a_sigma_uncapped_h']:.3f}) -> capped "
          f"({i1_primary['a_sigma_w']:+.3f}, {i1_primary['a_sigma_h']:+.3f}) sigma; "
          f"achieved mode change=({achieved['w']:+.5f}, {achieved['h']:+.5f}); "
          f"linear extrap=({lin_w:+.5f}, {lin_h:+.5f}); "
          f"corrected_fraction=({results['fitted_params']['corrected_fraction_w']:.3e}, "
          f"{results['fitted_params']['corrected_fraction_h']:.3e})")
    print(f"I1 single-direction achieved (same 10-sigma displacement): "
          f"u_rw_only=({achieved_single_dir['u_rw_only']['achieved_mode_change_w']:+.5f}, "
          f"{achieved_single_dir['u_rw_only']['achieved_mode_change_h']:+.5f}) "
          f"u_rh_only=({achieved_single_dir['u_rh_only']['achieved_mode_change_w']:+.5f}, "
          f"{achieved_single_dir['u_rh_only']['achieved_mode_change_h']:+.5f})")
    for name, r in interventions.items():
        print(f"{name}: steps={r['steps']} admitted={r['admitted']} verdict={r['verdict']}")
    print(f"step4 max single-group shares: " + ", ".join(
        f"{n}={r['step4_detail']['max_single_group_share']}" for n, r in interventions.items()))
    for name, r in exploratory.items():
        print(f"[exploratory] {name}: d_overall="
              f"{r['delta_vs_L0@0.5_overall_pp']['mean']:+.3f}pp "
              f"(not admitted)")
    print(f"done in {elapsed}s")


if __name__ == "__main__":
    main()
