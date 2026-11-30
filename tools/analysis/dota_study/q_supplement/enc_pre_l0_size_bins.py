"""Size-binned error analysis of the three absolute-box regression heads.

Inputs: out/dota_study/q_supplement/enc_pre_box_val.npz
  enc_box = sigmoid(init_refs) = enc_topk_bbox_unact (deim_decoder.py:967, enc_bbox_head)
  pre_box = pre_bbox_head output (deim_decoder.py:338)
  l0_box  = dec_bbox_head[0] output applied to pre_box (deim_decoder.py:343)

For each of the Q1 six short-side bins, report for EACH stage:
  - median signed / abs width & height error vs matched GT (in diagnostic mode
    units: S*(pred/gt - 1), S=4, so comparable with V1's mode analysis)
  - median area ratio (pred_area / gt_area)
  - median IoU and the <0.5 fraction (recomputed from the stored quads is not
    available here; we use ie/ip/il already stored)
  - the incremental change from the previous stage (enc->pre, pre->L0)

Also: decompose "which stage first pushes the box out of IoU 0.5" on the FULL
encoder-covered population (no ip>=0.5 filter), which our earlier L0 diagnosis
could not do.

Outputs: out/dota_study/q_supplement/enc_pre_l0_size_bins.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path("/mnt/d/cx/thired/deimv2_daod")
sys.path.insert(0, str(REPO / "tools/analysis/dota_study/l0_vis"))
from common import match_gt, orig_ids  # noqa: E402

OUT = REPO / "out/dota_study/q_supplement"
S = 4.0
SIZE_EDGES = [0.0, 8.0, 12.0, 16.0, 24.0, 32.0, np.inf]


def save_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=float), encoding="utf-8")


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


def stage_stats(pred, gt, iou_v, mask, groups):
    """size/area error of one stage's absolute box vs matched GT."""
    p, g = pred[mask].copy(), gt[mask]
    # IMPORTANT: pred boxes are NORMALIZED [0,1] (cx,cy,w,h); gt boxes are in
    # PIXELS. Convert pred xywh to pixels before any size comparison (angle
    # is already physical radians in both and needs no conversion).
    p[:, :4] *= 1024.0
    # matched representation: use pred's angle to pick the equivalent GT rep
    # (same rule as all earlier L0 diagnostics, common.match_gt)
    gm, _ = match_gt(p, g)
    mw = S * (p[:, 2] / gm[:, 2] - 1.0)
    mh = S * (p[:, 3] / gm[:, 3] - 1.0)
    area_ratio = (p[:, 2] * p[:, 3]) / np.maximum(gm[:, 2] * gm[:, 3], 1e-9)
    v = iou_v[mask]
    return {
        "n": int(mask.sum()),
        "median_mode_w_signed": float(np.median(mw)),
        "median_mode_w_abs": float(np.median(np.abs(mw))),
        "median_mode_h_signed": float(np.median(mh)),
        "median_mode_h_abs": float(np.median(np.abs(mh))),
        "median_area_ratio": float(np.median(area_ratio)),
        "median_iou": float(np.median(v)),
        "frac_iou_lt_0.5": float((v < 0.5).mean()),
        "frac_iou_ge_0.5": float((v >= 0.5).mean()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default=str(OUT / "enc_pre_box_val.npz"))
    ap.add_argument("--out", default=str(OUT / "enc_pre_l0_size_bins.json"))
    args = ap.parse_args()
    npz_path, out_path = Path(args.npz), Path(args.out)
    z = np.load(npz_path, allow_pickle=True)
    short = np.asarray(z["short"], np.float64)
    enc = np.asarray(z["enc_box"], np.float64)
    pre = np.asarray(z["pre_box"], np.float64)
    l0 = np.asarray(z["l0_box"], np.float64)
    gt = np.asarray(z["gt_box"], np.float64)
    ie = np.asarray(z["ie"], np.float64)
    ip = np.asarray(z["ip"], np.float64)
    il = np.asarray(z["il"], np.float64)
    groups = orig_ids(np.asarray(z["patch"]))

    sidx = bin_idx(short, SIZE_EDGES)
    slab = bin_labels(SIZE_EDGES)

    res = {
        "note": ("full encoder-covered population (ie>=0.5), NO ip>=0.5 filter — "
                 "unlike the earlier L0 diagnosis which excluded pre-stage failures"),
        "caveat_enc_column": ("enc_bbox_head's frac_iou_lt_0.5 is ALWAYS 0 by construction: "
                              "this collection filters ie>=0.5, so encoder-stage failures "
                              "are not in the sample. The enc mode/area numbers are still "
                              "valid for the covered population; its failure RATE cannot be "
                              "measured here."),
        "rows": int(len(short)),
        "formula": {"mode_w": "S*(pred_w/gt_w-1)", "mode_h": "S*(pred_h/gt_h-1)", "S": S,
                    "area_ratio": "pred_w*pred_h/(gt_w*gt_h)"},
        "by_size": {},
    }
    for i, lab in enumerate(slab):
        m = sidx == i
        if not m.any():
            res["by_size"][lab] = None
            continue
        res["by_size"][lab] = {
            "enc_bbox_head": stage_stats(enc, gt, ie, m, groups),
            "pre_bbox_head": stage_stats(pre, gt, ip, m, groups),
            "l0_bbox_head": stage_stats(l0, gt, il, m, groups),
        }

    # global: where does IoU first drop below 0.5 (full population)
    overall = {}
    for name, v in (("enc", ie), ("pre", ip), ("l0", il)):
        overall[name] = {"median_iou": float(np.median(v)),
                         "frac_lt_0.5": float((v < 0.5).mean())}
    res["overall_iou"] = overall
    res["first_drop_below_0.5"] = {
        "enc_lost": int((ie < 0.5).sum()),
        "pre_lost_given_enc_ok": int(((ie >= 0.5) & (ip < 0.5)).sum()),
        "l0_lost_given_pre_ok": int(((ie >= 0.5) & (ip >= 0.5) & (il < 0.5)).sum()),
        "note": "counts are mutually exclusive stages; full encoder-covered population",
    }
    save_json(out_path, res)

    print(f"=== rows={len(short)} (full encoder-covered, no ip filter) ===")
    print(f"{'bin':10s} {'stage':14s} {'n':>7s} {'mode_w':>8s} {'mode_h':>8s} {'area':>7s} {'IoU':>7s} {'<0.5%':>7s}")
    for lab in slab:
        d = res["by_size"][lab]
        if d is None:
            continue
        for stage in ("enc_bbox_head", "pre_bbox_head", "l0_bbox_head"):
            s = d[stage]
            print(f"{lab:10s} {stage:14s} {s['n']:7d} {s['median_mode_w_signed']:+8.3f} "
                  f"{s['median_mode_h_signed']:+8.3f} {s['median_area_ratio']:7.3f} "
                  f"{s['median_iou']:7.4f} {s['frac_iou_lt_0.5'] * 100:6.1f}%")
    print("\noverall:", json.dumps(overall, ensure_ascii=False))
    print("first drop:", json.dumps(res["first_drop_below_0.5"], ensure_ascii=False))
    print("wrote", out_path)


if __name__ == "__main__":
    main()
