"""C01: training FGL target fidelity check, layer by layer (plan 1.3/1.6;
review 20261120_0929 I05).

The old C01 only evaluated the raw continuous formula on the collect-time
``gt_box`` representation.  The review requires distinguishing:
  A  raw continuous inverse using the COLLECT corner convention (gt_box);
  B  the TRAINING dataset representation (xyxyxyxy_to_xywhr from the label
     corners, as used by engine/data/dataset/dota_dataset.py);
  C  the ACTUAL training bin/interpolation target produced by
     engine.deim.dfine_utils.bbox2distance_obb(..., obbox_rep_dim=5) +
     translate_gt (called by engine/deim/deim_criterion.py with the pre box as
     reference and the matched GT as bbox, reg_max=32, reg_scale=4, up=[0.5]);
  D  the effect of the diagnostic OBB-equivalent matching on the representation.

Each layer is reported separately; no layer is mixed into a single number and no
root-cause claim is made from the differences.

Outputs: c01_target_layers.json
"""
from __future__ import annotations

import numpy as np
import torch

from common import (  # noqa: E402
    OUT_DIR, S, load_val_unified, make_sets, match_gt, mode_targets, poly_iou,
    to_quads, save_json,
)
from engine.deim.dfine_utils import bbox2distance_obb, weighting_function  # noqa: E402
from engine.deim.obb_geometry import (  # noqa: E402
    periodic_angle_distance, xyxyxyxy_to_xywhr,
)

HW = 1024
REG_MAX = 32
REG_SCALE = 4.0
# The real training path passes the decoder parameters, i.e. tensors of shape [1]
# (deim_decoder.py: self.up = [0.5], self.reg_scale = [4.0]); weighting_function
# concatenates tensors, so the [1] shape is required.
REG_SCALE_T = torch.tensor([REG_SCALE])
UP = torch.tensor([0.5])


def raw_mode_targets(pre, gt):
    """Continuous diagnostic/fgl mode target S*(gt/pre - 1) per dimension."""
    mw = S * (gt[:, 2] / pre[:, 2] - 1.0)
    mh = S * (gt[:, 3] / pre[:, 3] - 1.0)
    return mw, mh


def main():
    z = load_val_unified()
    sets = make_sets(z)
    pre_mask = sets["pre"]
    idx = np.where(pre_mask)[0]
    n = len(idx)

    pre = z["pre_box"][pre_mask].astype(np.float64)
    gt_box = z["gt_box"][pre_mask].astype(np.float64)                 # collect convention
    gt_corners = z["gt_corners"][pre_mask].reshape(-1, 4, 2).astype(np.float64)

    points = torch.tensor(pre, dtype=torch.float32)
    up = UP

    # ------------------------------------------------------------------ A
    tw_f_raw, th_f_raw = raw_mode_targets(pre, gt_box)
    gtm_cur, swapped_cur = match_gt(pre.astype(np.float32), gt_box.astype(np.float32))
    tw_diag, th_diag = mode_targets(pre.astype(np.float32), gtm_cur)
    dmode_w_swap = np.abs(tw_diag - tw_f_raw)[swapped_cur]
    dmode_h_swap = np.abs(th_diag - th_f_raw)[swapped_cur]
    layer_a = {
        "definition": "raw continuous inverse S*(gt/pre - 1) with the COLLECT-time gt_box "
                      "(read_gt: first-point adjacent edges), no equivalence matching",
        "swap_rate_vs_diagnostic": float(swapped_cur.mean()),
        "n_swapped": int(swapped_cur.sum()),
        "swapped_abs_dmode_w": {
            "median": float(np.median(dmode_w_swap)),
            "p90": float(np.percentile(dmode_w_swap, 90)),
            "max": float(dmode_w_swap.max()),
        },
        "swapped_abs_dmode_h": {
            "median": float(np.median(dmode_h_swap)),
            "p90": float(np.percentile(dmode_h_swap, 90)),
            "max": float(dmode_h_swap.max()),
        },
        "frac_rows_abs_dmode_any_gt_0.5": float(
            (np.maximum(np.abs(tw_diag - tw_f_raw), np.abs(th_diag - th_f_raw)) > 0.5).mean()),
        "mode_w_max": float(np.abs(tw_f_raw).max()),
        "mode_h_max": float(np.abs(th_f_raw).max()),
        "note": "raw(no matching) vs diagnostic(matched) at the collect representation level",
    }

    # ------------------------------------------------------------------ B
    corners_norm = torch.tensor(gt_corners / HW, dtype=torch.float32)   # dataset transform normalizes
    gt_ds = xyxyxyxy_to_xywhr(corners_norm).numpy().astype(np.float64)
    dw = np.abs(gt_ds[:, 2] - gt_box[:, 2])
    dh = np.abs(gt_ds[:, 3] - gt_box[:, 3])
    dhw = np.maximum(dw, dh)
    dtheta = np.abs((gt_ds[:, 4] - gt_box[:, 4] + np.pi / 2) % np.pi - np.pi / 2)
    layer_b = {
        "definition": "TRAINING dataset representation: engine.deim.obb_geometry.xyxyxyxy_to_xywhr "
                      "on label corners / 1024 (dota_dataset.py DOTA branch, then OBBConvertBoxes normalize)",
        "median_abs_dw": float(np.median(dw)),
        "max_abs_dw": float(dw.max()),
        "median_abs_dh": float(np.median(dh)),
        "max_abs_dh": float(dh.max()),
        "median_abs_dtheta_rad": float(np.median(dtheta)),
        "max_abs_dtheta_rad": float(dtheta.max()),
        "n_rows_dw_or_dh_gt_1e-6": int((dhw > 1e-6).sum()),
        "n_rows_dtheta_gt_1e-5": int((dtheta > 1e-5).sum()),
        "n_rows": int(n),
        "note": "corner-convention difference of the annotation conversion layer; not a data error",
    }

    # ------------------------------------------------------------------ C
    bbox = torch.tensor(gt_ds, dtype=torch.float32)
    enc_idx, weight_right, weight_left = bbox2distance_obb(
        points, bbox, REG_MAX, REG_SCALE_T, up, obbox_rep_dim=5)
    enc_idx = enc_idx.reshape(n, 5)
    weight_right = weight_right.reshape(n, 5)
    weight_left = weight_left.reshape(n, 5)
    W = weighting_function(REG_MAX, up, REG_SCALE_T)                    # [33]
    i0 = torch.clamp(torch.floor(enc_idx).long(), 0, REG_MAX)
    i1 = torch.clamp(i0 + 1, 0, REG_MAX)
    recon = W[i0] * weight_left + W[i1] * weight_right                   # [n,5] represented target

    # continuous targets, replicating bbox2distance_obb(obbox_rep_dim=5)
    gt_x1 = bbox[:, 0] - bbox[:, 2] / 2
    gt_y1 = bbox[:, 1] - bbox[:, 3] / 2
    gt_x2 = bbox[:, 0] + bbox[:, 2] / 2
    gt_y2 = bbox[:, 1] + bbox[:, 3] / 2
    pw = points[:, 2] / REG_SCALE + 1e-16
    ph = points[:, 3] / REG_SCALE + 1e-16
    half = 0.5 * REG_SCALE
    left = (points[:, 0] - gt_x1) / pw - half
    top = (points[:, 1] - gt_y1) / ph - half
    right = (gt_x2 - points[:, 0]) / pw - half
    bottom = (gt_y2 - points[:, 1]) / ph - half
    angle_lens = periodic_angle_distance(points[:, 4:5], bbox[:, 4:5], True) * REG_SCALE
    cont = torch.stack([left, top, right, bottom, angle_lens[:, 0]], dim=-1).numpy().astype(np.float64)

    recon_np = recon.detach().numpy().astype(np.float64)
    valid = ((cont[:, :4] >= -REG_SCALE) & (cont[:, :4] <= REG_SCALE)).all(axis=1)
    interp_err = np.abs(recon_np[valid, :4] - cont[valid, :4])
    mode_w_enc = recon_np[:, 0] + recon_np[:, 2]
    mode_h_enc = recon_np[:, 1] + recon_np[:, 3]
    mode_w_cont = cont[:, 0] + cont[:, 2]
    mode_h_cont = cont[:, 1] + cont[:, 3]
    any_outside = (np.abs(cont[:, :4]) > REG_SCALE).any(axis=1)
    any_outside5 = (np.abs(cont) > REG_SCALE).any(axis=1)
    support = {
        "definition": "continuous 4-distance target components outside the project support [-4,4]",
        "frac_rows_any_dim_outside": float(any_outside.mean()),
        "n_rows_any_dim_outside": int(any_outside.sum()),
        "frac_rows_any_dim_outside_incl_angle": float(any_outside5.mean()),
        "n_rows_any_dim_outside_incl_angle": int(any_outside5.sum()),
        "n_rows": int(n),
        "calibration_note": "the 4-distance support number (about 14.9%) is the same calibration as the "
                            "review's 7,441/49,768; including the angle dimension (|dθ*4|>4, i.e. |dθ|>1 rad) "
                            "raises the any-outside share to about 48.8% -- both are reported, not mixed",
        "per_dim_abs_max": {
            "d0_left": float(np.abs(cont[:, 0]).max()),
            "d1_top": float(np.abs(cont[:, 1]).max()),
            "d2_right": float(np.abs(cont[:, 2]).max()),
            "d3_bottom": float(np.abs(cont[:, 3]).max()),
            "d4_angle": float(np.abs(cont[:, 4]).max()),
        },
        "per_dim_frac_outside": {
            "d0_left": float((np.abs(cont[:, 0]) > REG_SCALE).mean()),
            "d1_top": float((np.abs(cont[:, 1]) > REG_SCALE).mean()),
            "d2_right": float((np.abs(cont[:, 2]) > REG_SCALE).mean()),
            "d3_bottom": float((np.abs(cont[:, 3]) > REG_SCALE).mean()),
        },
    }
    diff_enc_diag_w = np.abs(mode_w_enc - tw_diag)
    diff_enc_diag_h = np.abs(mode_h_enc - th_diag)
    layer_c = {
        "definition": "training encoding function on the selected encoder-best diagnostic pairing: "
                      "engine.deim.dfine_utils.bbox2distance_obb(pre_box, dataset_rep_GT, "
                      "reg_max=32, reg_scale=4.0, up=[0.5], obbox_rep_dim=5) + translate_gt; "
                      "same function/parameters as engine/deim/deim_criterion.py, but NOT the "
                      "criterion matcher (indices_go) target distribution",
        "call_path": {
            "criterion": "engine/deim/deim_criterion.py: bbox2distance_obb(ref_points, target_boxes, "
                         "self.reg_max, outputs['reg_scale'], outputs['up'], obbox_rep_dim=self.obbox_rep_dim)",
            "config": "configs/custom_obb/dota15/sp_ft_rep3.yml: reg_max=32, obbox_rep_dim=5, "
                      "angle_rep=3, box_mode=obb; reg_scale=4.0 (model decoder)",
            "up": "decoder up parameter = [0.5] (deim_decoder.py / dfine_decoder.py)",
        },
        "support": support,
        "mode_w_max_encoded": float(np.abs(mode_w_enc).max()),
        "mode_h_max_encoded": float(np.abs(mode_h_enc).max()),
        "mode_w_max_continuous": float(np.abs(mode_w_cont).max()),
        "encode_interpolation_max_err_insupport": float(interp_err.max()) if len(interp_err) else None,
        "encode_interpolation_note": "for in-support rows the piecewise-linear bin interpolation "
                                     "reproduces the continuous target; this is the path proof",
        "n_rows_in_support": int(valid.sum()),
        "mode_encoded_vs_diagnostic": {
            "abs_dmode_w": {"median": float(np.median(diff_enc_diag_w)),
                            "p90": float(np.percentile(diff_enc_diag_w, 90)),
                            "max": float(diff_enc_diag_w.max())},
            "abs_dmode_h": {"median": float(np.median(diff_enc_diag_h)),
                            "p90": float(np.percentile(diff_enc_diag_h, 90)),
                            "max": float(diff_enc_diag_h.max())},
            "frac_rows_gt_0.5": float((np.maximum(diff_enc_diag_w, diff_enc_diag_h) > 0.5).mean()),
            "frac_rows_gt_4": float((np.maximum(diff_enc_diag_w, diff_enc_diag_h) > 4.0).mean()),
        },
    }

    # round trip: decoded encoded target vs dataset-representation GT rectangle
    from engine.deim.dfine_utils import distance2bbox_obb
    # IMPORTANT: the distance channel for the angle is the angle target in DISTANCE
    # units (signed_delta * reg_scale = cont[:,4]); distance2bbox_obb divides it by
    # reg_scale again.  In the old draft the value had been pre-divided twice.
    support5 = (np.abs(cont) <= REG_SCALE).all(axis=1)
    dist5 = torch.cat([recon[:, :4].detach(),
                       recon[:, 4:5].detach()], dim=-1)
    box_rt = distance2bbox_obb(points, dist5, REG_SCALE_T).numpy().astype(np.float64)
    dist5_cont = torch.cat([torch.tensor(cont[:, :4], dtype=torch.float32),
                            torch.tensor(cont[:, 4:5], dtype=torch.float32)], dim=-1)
    box_rt_cont = distance2bbox_obb(points, dist5_cont, REG_SCALE_T).numpy().astype(np.float64)
    q_rt = to_quads(box_rt.astype(np.float32))
    q_rt_cont = to_quads(box_rt_cont.astype(np.float32))
    q_gt = to_quads(gt_ds.astype(np.float32))
    iou_rt = np.array([poly_iou(q_rt[i], q_gt[i]) for i in range(n)])
    iou_rt_cont = np.array([poly_iou(q_rt_cont[i], q_gt[i]) for i in range(n)])
    iou_in = iou_rt[support5]
    iou_in_cont = iou_rt_cont[support5]
    layer_c["roundtrip"] = {
        "definition": "distance2bbox_obb(pre, [encoded_distance5], 4.0) vs the dataset-representation "
                      "GT rectangle; rows with all five target dimensions inside [-4,4] only",
        "n_rows": int(len(iou_in)),
        "median_iou": float(np.median(iou_in)) if len(iou_in) else None,
        "p10_iou": float(np.percentile(iou_in, 10)) if len(iou_in) else None,
        "mean_iou": float(iou_in.mean()) if len(iou_in) else None,
        "median_iou_continuous_target": float(np.median(iou_in_cont)) if len(iou_in_cont) else None,
        "median_iou_four_dim_support_rows": float(
            np.median(iou_rt[valid])) if valid.any() else None,
        "note": "the encoded (piecewise-linear bin) target reproduces the continuous target for "
                "in-support rows; the continuous-target decode IoU is the algebraic inverse check",
        "support_only": True,
    }

    # ------------------------------------------------------------------ D
    gtm_b, swapped_b = match_gt(pre.astype(np.float32), gt_ds.astype(np.float32))
    tw_diag_b, th_diag_b = mode_targets(pre.astype(np.float32), gtm_b)
    d_diag = np.maximum(np.abs(tw_diag_b - tw_diag), np.abs(th_diag_b - th_diag))
    d_raw = np.maximum(np.abs(tw_diag_b - tw_f_raw), np.abs(th_diag_b - th_f_raw))
    layer_d = {
        "definition": "diagnostic OBB-equivalent matching applied to the dataset representation "
                      "vs the collect representation; isolates the representation-matching effect",
        "swap_rate_dataset_rep": float(swapped_b.mean()),
        "swap_rate_collect_rep": float(swapped_cur.mean()),
        "abs_swap_share_change": float(abs(swapped_b.mean() - swapped_cur.mean())),
        "diagnostic_dataset_rep_vs_diagnostic_collect_rep": {
            "median_abs_dmode": float(np.median(d_diag)),
            "p90_abs_dmode": float(np.percentile(d_diag, 90)),
            "max_abs_dmode": float(d_diag.max()),
            "frac_rows_gt_0.5": float((d_diag > 0.5).mean()),
        },
        "diagnostic_dataset_rep_vs_raw_collect": {
            "median_abs_dmode": float(np.median(d_raw)),
            "p90_abs_dmode": float(np.percentile(d_raw, 90)),
            "max_abs_dmode": float(d_raw.max()),
            "frac_rows_gt_0.5": float((d_raw > 0.5).mean()),
        },
    }

    out = {
        "n_rows": int(n),
        "row_set": "val pre-covered rows (NPZ order)",
        "layers": {
            "A_raw_continuous_collect": layer_a,
            "B_dataset_representation": layer_b,
            "C_training_encoded_target": layer_c,
            "D_matched_representation_effect": layer_d,
        },
        "notes": [
            "Layer A is the collect-convention continuous inverse only; it cannot be called "
            "the training FGL target by itself.",
            "Layer B/C/D are reported separately; differences are diagnostic facts, not proof "
            "of a training-target defect.",
            "No layer was mixed into a single summary number.",
            "SCOPE LIMIT (re-review 20261120_1531 section 2.2): Layer C checks the TRAINING "
            "ENCODING FUNCTION (bbox2distance_obb/translate_gt/bin mapping) on the encoder-best "
            "query pairing selected here. The real criterion builds matcher indices (indices_go) "
            "per forward and caches the FGL target on those pairs; this round does NOT prove the "
            "two pairings are identical, so the Layer C values must NOT be presented as the "
            "criterion's actual training-target distribution.",
            "CLOSED caveat (re-review 20261120_1531 section 2.1): the earlier worry that a "
            "shifted-normalized angle could reach bbox2distance_obb is ruled out by static code -- "
            "the decoder outer layer converts shifted-normalized angles to physical radians before "
            "writing out_refs, the dataset keeps physical angles, and pre_box/ref_points correspond "
            "on the same query. No angle-representation caveat remains open.",
        ],
    }
    save_json(out, "c01_target_layers.json")
    print(f"C01 n_rows={n}")
    print(f"  A swap_rate={layer_a['swap_rate_vs_diagnostic']:.4f} "
          f"mode_w_max={layer_a['mode_w_max']:.2f}")
    print(f"  B rows dw/dh>1e-6={layer_b['n_rows_dw_or_dh_gt_1e-6']} "
          f"dtheta>1e-5={layer_b['n_rows_dtheta_gt_1e-5']} "
          f"median|dw|={layer_b['median_abs_dw']:.2e} max|dw|={layer_b['max_abs_dw']:.4f}")
    print(f"  C outside[-4,4]={layer_c['support']['frac_rows_any_dim_outside']:.4f} "
          f"mode_w_max_enc={layer_c['mode_w_max_encoded']:.2f} "
          f"interp_err={layer_c['encode_interpolation_max_err_insupport']:.2e} "
          f"roundtrip_medIoU={layer_c['roundtrip']['median_iou']:.4f}")
    print(f"  D swapB={layer_d['swap_rate_dataset_rep']:.4f} "
          f"diagB-vs-diagA median|d|={layer_d['diagnostic_dataset_rep_vs_diagnostic_collect_rep']['median_abs_dmode']:.4f}")


if __name__ == "__main__":
    main()
