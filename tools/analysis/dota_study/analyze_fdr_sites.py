"""Analyze L0 FDR three-site probe: distributions, oracle distance, Integral range, decoder variants."""
from __future__ import annotations

import json
import os
from pathlib import Path

import cv2
import numpy as np
import torch
import sys
sys.path.insert(0, "/mnt/d/cx/thired/deimv2_daod")

from engine.deim.dfine_utils import distance2bbox_obb, weighting_function
from engine.deim.obb_geometry import xywhr_to_xyxyxyxy

ROOT = Path(os.environ.get("FDR_ROOT", "/mnt/d/cx/thired/deimv2_daod/out/dota_study/fdr_sites"))
PATTERN = os.environ.get("FDR_PATTERN", "fdr_val_shard*.npz")
OUT = ROOT / os.environ.get("FDR_OUT", "summary_fdr_sites.json")


def load():
    zs = []
    for p in sorted(ROOT.glob(PATTERN)):
        zs.append(np.load(p, allow_pickle=True))
        print("loaded", p.name, "rows", len(zs[-1]["ie"]))
    out = {}
    keys = ["patches", "cls", "short", "q", "ie", "ip", "il", "pre_box", "l0_box",
            "gt_box", "ref_phys", "distance", "pred_corners", "pre_score", "l0_score",
            "project", "reg_scale", "reg_max"]
    for k in keys:
        if k in ("project", "reg_scale", "reg_max"):
            out[k] = zs[0][k]
        elif k == "pred_corners":
            out[k] = np.concatenate([z[k] for z in zs], axis=0)
        else:
            out[k] = np.concatenate([z[k] for z in zs], axis=0)
    return out


def iou(a, b):
    aa = abs(cv2.contourArea(a)); bb = abs(cv2.contourArea(b))
    if aa <= 0 or bb <= 0:
        return 0.0
    inter, _ = cv2.intersectConvexConvex(a, b)
    return max(float(inter), 0.0) / (aa + bb - max(float(inter), 0.0) + 1e-9)


def quads(boxes, size=1024):
    b = torch.tensor(boxes, dtype=torch.float32)
    b = b.clone(); b[:, :2] *= size; b[:, 2:4] *= size
    return xywhr_to_xyxyxyxy(b).numpy()


def decode(ref, dist, S):
    r = torch.tensor(ref, dtype=torch.float32)
    d = torch.tensor(dist, dtype=torch.float32)
    out = distance2bbox_obb(r, d, float(S))
    return out.numpy()


def decode_local(ref, dist, S):
    """Diagnostic local-frame 5D decode; offsets are interpreted in ref local axes."""
    r = np.asarray(ref, dtype=np.float64); d = np.asarray(dist, dtype=np.float64)
    w = r[:, 2]; h = r[:, 3]; th = r[:, 4]
    w_new = w * (1 + (d[:, 0] + d[:, 2]) / S)
    h_new = h * (1 + (d[:, 1] + d[:, 3]) / S)
    dx = (d[:, 2] - d[:, 0]) * w / (2 * S)
    dy = (d[:, 3] - d[:, 1]) * h / (2 * S)
    cx = r[:, 0] + dx * np.cos(th) - dy * np.sin(th)
    cy = r[:, 1] + dx * np.sin(th) + dy * np.cos(th)
    t_new = (th + d[:, 4] / S) % np.pi
    return np.stack([cx, cy, w_new, h_new, t_new], 1)


def oracle_distance(ref, gt, S):
    wfac = gt[:, 2] / ref[:, 2] - 1.0
    hfac = gt[:, 3] / ref[:, 3] - 1.0
    dx = gt[:, 0] - ref[:, 0]
    dy = gt[:, 1] - ref[:, 1]
    d0 = S / 2 * (wfac - 2 * dx / ref[:, 2])
    d2 = S / 2 * (wfac + 2 * dx / ref[:, 2])
    d1 = S / 2 * (hfac - 2 * dy / ref[:, 3])
    d3 = S / 2 * (hfac + 2 * dy / ref[:, 3])
    dth = S * (((gt[:, 4] - ref[:, 4] + np.pi / 2) % np.pi) - np.pi / 2)
    return np.stack([d0, d1, d2, d3, dth], axis=1)


def coverage(boxes, gt_quads):
    q = quads(boxes)
    vals = [iou(a, b) for a, b in zip(q, gt_quads)]
    return np.array(vals)


def match_gt_to_ref(ref, gt):
    """Choose the equivalent GT representation (w/h, theta) or (h/w, theta+pi/2)
    whose angle is closest to ref, so the angle comparison is representation-invariant."""
    t0 = gt[:, 4]
    t1 = (gt[:, 4] + np.pi / 2) % np.pi
    e0 = np.abs(((t0 - ref[:, 4] + np.pi / 2) % np.pi) - np.pi / 2)
    e1 = np.abs(((t1 - ref[:, 4] + np.pi / 2) % np.pi) - np.pi / 2)
    swap = e1 < e0
    out = gt.copy()
    out[swap, 2] = gt[swap, 3]
    out[swap, 3] = gt[swap, 2]
    out[swap, 4] = t1[swap]
    return out, swap


def summarize(name, z, S):
    n = len(z["ie"])
    if n == 0:
        return {"rows": 0}
    small = z["short"] < 16
    pre = z["ip"] >= 0.5
    lost = pre & (z["il"] < 0.5)
    kept = pre & (z["il"] >= 0.5)
    print(f"\n===== {name}: rows={n}, pre_covered={pre.sum()}, lost={lost.sum()}, kept={kept.sum()} =====")
    out = {"rows": n, "pre_covered": int(pre.sum()), "lost": int(lost.sum()), "kept": int(kept.sum()),
           "pre_cov": float(pre.mean()), "l0_cov_given_pre": float(np.mean(z["il"][pre] >= 0.5))}

    gt_raw = z["gt_box"]
    gt_q = quads(gt_raw)
    ref = z["ref_phys"]
    gt_box, gt_swap = match_gt_to_ref(ref, gt_raw)
    dp = z["distance"]
    do = oracle_distance(ref, gt_box, S)
    out["gt_swap_rate"] = float(gt_swap.mean())

    # site B: Integral reconstruction
    proj = torch.tensor(z["project"], dtype=torch.float32)
    recon = torch.softmax(torch.tensor(z["pred_corners"], dtype=torch.float32), dim=-1) @ proj
    out["integral_recon_max_abs"] = float((recon.numpy() - dp).__abs__().max())

    # site C: raw oracle decode
    dec_o = decode(ref, do, S)
    iou_o = coverage(dec_o, gt_q)
    out["oracle_decode_iou_mean"] = float(iou_o.mean())
    out["oracle_decode_cov50"] = float((iou_o >= 0.5).mean())
    out["oracle_decode_bad"] = int((iou_o < 0.5).sum())
    out["oracle_decode_max_xywh_err"] = float(np.abs(dec_o[:, :4] - gt_box[:, :4]).max())
    out["oracle_decode_max_theta_err"] = float(np.abs(((dec_o[:, 4] - gt_box[:, 4] + np.pi / 2) % np.pi) - np.pi / 2).max())

    # angle errors relative to matched GT representation
    gt_theta = gt_box[:, 4]

    def adiff(a, b):
        return np.abs(((a - b + np.pi / 2) % np.pi) - np.pi / 2)

    out["angle"] = {
        "pre_gt_med": float(np.median(adiff(ref[:, 4], gt_theta))),
        "l0_gt_med": float(np.median(adiff(z["l0_box"][:, 4], gt_theta))),
        "lost_pre_gt_med": float(np.median(adiff(ref[lost, 4], gt_theta[lost]))) if lost.any() else None,
        "lost_l0_gt_med": float(np.median(adiff(z["l0_box"][lost, 4], gt_theta[lost]))) if lost.any() else None,
        "kept_pre_gt_med": float(np.median(adiff(ref[kept, 4], gt_theta[kept]))) if kept.any() else None,
        "kept_l0_gt_med": float(np.median(adiff(z["l0_box"][kept, 4], gt_theta[kept]))) if kept.any() else None,
        "lost_abs_dtheta_pred_med": float(np.median(np.abs(dp[lost, 4]))) if lost.any() else None,
        "lost_abs_dtheta_oracle_med": float(np.median(np.abs(do[lost, 4]))) if lost.any() else None,
    }
    print("  angle", out["angle"])

    # aspect bins from matched GT
    aspect = np.maximum(gt_box[:, 2], gt_box[:, 3]) / np.maximum(np.minimum(gt_box[:, 2], gt_box[:, 3]), 1e-9)
    out["aspect_bins"] = {}
    for aname, amask in [("<1.5", aspect < 1.5), ("1.5-3", (aspect >= 1.5) & (aspect < 3)),
                         (">=3", aspect >= 3)]:
        am = amask & pre
        out["aspect_bins"][aname] = {
            "n": int(am.sum()),
            "lost_rate": float(np.mean(z["il"][am] < 0.5)) if am.any() else None,
            "median_angle_err": float(np.median(adiff(ref[am, 4], gt_box[am, 4]))) if am.any() else None,
        }

    # C2: local-frame decoder with predicted distance
    loc = decode_local(ref, dp, S)
    loc_c = coverage(loc, gt_q)
    lc = loc_c >= 0.5
    out["local_frame"] = {
        "cov50": float(lc.mean()),
        "cov50_pre": float(lc[pre].mean()),
        "cov50_lost": float(lc[lost].mean()) if lost.any() else 0.0,
        "iou_mean": float(loc_c.mean()),
    }
    print("  local_frame", out["local_frame"])

    # oracle variants
    variants = {}
    variants["full"] = do
    # width only: oracle width sum, predicted center difference
    variants["width"] = dp.copy()
    sw = do[:, 0] + do[:, 2]; dw = dp[:, 2] - dp[:, 0]
    variants["width"][:, 0] = (sw - dw) / 2; variants["width"][:, 2] = (sw + dw) / 2
    sh = do[:, 1] + do[:, 3]; dh = dp[:, 3] - dp[:, 1]
    variants["height"] = dp.copy()
    variants["height"][:, 1] = (sh - dh) / 2; variants["height"][:, 3] = (sh + dh) / 2
    variants["center"] = dp.copy()
    ow = do[:, 2] - do[:, 0]; pw = dp[:, 0] + dp[:, 2]
    variants["center"][:, 0] = (pw - ow) / 2; variants["center"][:, 2] = (pw + ow) / 2
    oh = do[:, 3] - do[:, 1]; ph = dp[:, 1] + dp[:, 3]
    variants["center"][:, 1] = (ph - oh) / 2; variants["center"][:, 3] = (ph + oh) / 2
    variants["angle"] = dp.copy(); variants["angle"][:, 4] = do[:, 4]
    # xywh all oracle, angle predicted; and combinations
    variants["xywh"] = do.copy(); variants["xywh"][:, 4] = dp[:, 4]
    variants["w_h"] = dp.copy()
    sw = do[:, 0] + do[:, 2]; dw = dp[:, 2] - dp[:, 0]
    variants["w_h"][:, 0] = (sw - dw) / 2; variants["w_h"][:, 2] = (sw + dw) / 2
    sh = do[:, 1] + do[:, 3]; dh = dp[:, 3] - dp[:, 1]
    variants["w_h"][:, 1] = (sh - dh) / 2; variants["w_h"][:, 3] = (sh + dh) / 2
    variants["w_center"] = dp.copy()
    variants["w_center"][:, 0] = do[:, 0]; variants["w_center"][:, 2] = do[:, 2]
    variants["h_center"] = dp.copy()
    variants["h_center"][:, 1] = do[:, 1]; variants["h_center"][:, 3] = do[:, 3]
    out["variants"] = {}
    for k, d in variants.items():
        box = decode(ref, d, S)
        q = coverage(box, gt_q)
        c = q >= 0.5
        out["variants"][k] = {
            "cov50": float(c.mean()),
            "cov50_pre": float(c[pre].mean()),
            "cov50_lost": float(c[lost].mean()) if lost.any() else 0.0,
            "iou_mean": float(q.mean()),
        }
        print(f"  variant {k:7s} cov50={c.mean():.4f} pre={c[pre].mean():.4f} lost={c[lost].mean():.4f} iou={q.mean():.4f}")

    # predicted vs oracle distance
    err = dp - do
    out["dist_err_mean"] = err.mean(0).tolist()
    out["dist_err_abs_med"] = np.median(np.abs(err), axis=0).tolist()

    # common-mode
    out["common_mode"] = {
        "pred_alpha_gamma_corr": float(np.corrcoef(dp[:, 0], dp[:, 2])[0, 1]),
        "pred_beta_delta_corr": float(np.corrcoef(dp[:, 1], dp[:, 3])[0, 1]),
        "lost_abs_alpha_minus_gamma": float(np.median(np.abs(dp[lost, 0] - dp[lost, 2]))),
        "lost_abs_beta_minus_delta": float(np.median(np.abs(dp[lost, 1] - dp[lost, 3]))),
        "lost_mean_alpha_gamma": [float(dp[lost, 0].mean()), float(dp[lost, 2].mean())],
        "lost_mean_beta_delta": [float(dp[lost, 1].mean()), float(dp[lost, 3].mean())],
    }

    # site B: oracle bin range / interpolation
    lo, hi = z["project"][0], z["project"][-1]
    out["oracle_out_of_range"] = {i: int(((do[:, i] < lo) | (do[:, i] > hi)).sum()) for i in range(5)}
    out["oracle_out_of_range_total"] = int(((do < lo) | (do > hi)).any(axis=1).sum())
    # oracle bin expected distance: linear interpolation of project values
    proj_np = z["project"]
    bin_err = []
    bin_unrep = np.zeros(len(do), bool)
    for i in range(5):
        d = do[:, i]
        idx = np.searchsorted(proj_np, d, side="right") - 1
        unrep = (idx < 0) | (idx >= len(proj_np) - 1)
        bin_unrep |= unrep
        idxc = np.clip(idx, 0, len(proj_np) - 2)
        wl = proj_np[idxc]; wr = proj_np[idxc + 1]
        p = (d - wl) / (wr - wl + 1e-12)
        p = np.clip(p, 0, 1)
        approx = (1 - p) * wl + p * wr
        bin_err.append(np.where(unrep, np.nan, approx - d))
    out["oracle_bin_unrepresentable_rows"] = int(bin_unrep.sum())
    out["oracle_bin_max_abs_err"] = float(np.nanmax(np.abs(np.stack(bin_err, 1))))

    # site C: S_req from predicted distance
    wfac = gt_box[:, 2] / ref[:, 2] - 1
    hfac = gt_box[:, 3] / ref[:, 3] - 1
    denom_w = np.abs(wfac) > 1e-4
    denom_h = np.abs(hfac) > 1e-4
    sreq_w = (dp[:, 0] + dp[:, 2])[denom_w] / wfac[denom_w]
    sreq_h = (dp[:, 1] + dp[:, 3])[denom_h] / hfac[denom_h]
    out["S_req_w"] = {"median": float(np.median(sreq_w)), "p10": float(np.percentile(sreq_w, 10)),
                      "p90": float(np.percentile(sreq_w, 90)), "n": int(len(sreq_w))}
    out["S_req_h"] = {"median": float(np.median(sreq_h)), "p10": float(np.percentile(sreq_h, 10)),
                      "p90": float(np.percentile(sreq_h, 90)), "n": int(len(sreq_h))}
    out["S_sensitivity"] = {}
    for Sv in (2.0, 3.0, 4.0, 5.0, 6.0):
        box = decode(ref, dp, Sv)
        q = coverage(box, gt_q)
        c = q >= 0.5
        out["S_sensitivity"][str(Sv)] = {
            "cov50": float(c.mean()),
            "cov50_pre": float(c[pre].mean()),
            "cov50_lost": float(c[lost].mean()) if lost.any() else 0.0,
            "iou_mean": float(q.mean()),
        }
    print("  S_req_w", out["S_req_w"], "S_req_h", out["S_req_h"])
    print("  S_sensitivity", out["S_sensitivity"])
    print("  oracle range", out["oracle_out_of_range"], "bin unrep", out["oracle_bin_unrepresentable_rows"])
    return out


def main():
    z = load()
    S = float(z["reg_scale"][0])
    print("project range", z["project"][0], z["project"][-1], "S", S)
    out = {"S": S, "project": z["project"].tolist(), "all": summarize("all", z, S)}
    for name, mask in [("<16", z["short"] < 16), ("16-32", (z["short"] >= 16) & (z["short"] < 32)),
                       (">=32", z["short"] >= 32)]:
        out[name] = summarize(name, {k: (v[mask] if isinstance(v, np.ndarray) and v.shape[0] == len(mask) else v) for k, v in z.items()}, S)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
