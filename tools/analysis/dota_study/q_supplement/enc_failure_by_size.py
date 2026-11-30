"""Enc-stage failure analysis on the NO-ie-filter collection.

This closes the final blind spot: measure enc_bbox_head's OWN failure rate
(ie<0.5) by short-side bin, on ALL GT rows (no ie/ip filter).

For each bin:
  - n total, n ie<0.5, failure rate
  - median ie, and the mode_w/mode_h/area of enc_box vs GT on ALL rows
  - for the ie>=0.5 survivors, the subsequent pre/l0 drop (consistency check
    with the earlier ie-filtered analysis)

Input: out/dota_study/q_supplement/enc_all_val.npz (--no-ie-filter)
Output: out/dota_study/q_supplement/enc_failure_by_size.json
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
from common import match_gt  # noqa: E402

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


def enc_stats(enc, gt, mask):
    p, g = enc[mask].copy(), gt[mask]
    p[:, :4] *= 1024.0
    gm, _ = match_gt(p, g)
    mw = S * (p[:, 2] / np.maximum(gm[:, 2], 1e-6) - 1.0)
    mh = S * (p[:, 3] / np.maximum(gm[:, 3], 1e-6) - 1.0)
    ar = (p[:, 2] * p[:, 3]) / np.maximum(gm[:, 2] * gm[:, 3], 1e-9)
    return {"median_mode_w": float(np.median(mw)), "median_mode_h": float(np.median(mh)),
            "median_area_ratio": float(np.median(ar))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default=str(OUT / "enc_all_val.npz"))
    ap.add_argument("--out", default=str(OUT / "enc_failure_by_size.json"))
    args = ap.parse_args()
    z = np.load(args.npz, allow_pickle=True)
    short = np.asarray(z["short"], np.float64)
    enc = np.asarray(z["enc_box"], np.float64)
    gt = np.asarray(z["gt_box"], np.float64)
    ie = np.asarray(z["ie"], np.float64)
    ip = np.asarray(z["ip"], np.float64)
    il = np.asarray(z["il"], np.float64)
    sidx = bin_idx(short, SIZE_EDGES)
    slab = bin_labels(SIZE_EDGES)

    res = {
        "note": ("ALL GT rows, NO ie/ip filter — measures enc_bbox_head's own failure rate; "
                 "best of all 300 encoder boxes per GT"),
        "rows": int(len(short)),
        "by_size": {},
        "overall": {"n": int(len(short)),
                    "n_ie_lt_0.5": int((ie < 0.5).sum()),
                    "ie_fail_rate": float((ie < 0.5).mean()),
                    "median_ie": float(np.median(ie))},
    }
    for i, lab in enumerate(slab):
        m = sidx == i
        if not m.any():
            res["by_size"][lab] = None
            continue
        fail = m & (ie < 0.5)
        surv = m & (ie >= 0.5)
        d = {
            "n": int(m.sum()),
            "n_ie_lt_0.5": int(fail.sum()),
            "ie_fail_rate": float((ie[m] < 0.5).mean()),
            "median_ie": float(np.median(ie[m])),
            "enc_all_rows": enc_stats(enc, gt, m),
        }
        if fail.any():
            d["enc_failed_rows"] = enc_stats(enc, gt, fail)
        if surv.any():
            d["survivors"] = {
                "n": int(surv.sum()),
                "pre_drop_below_0.5": float((ip[surv] < 0.5).mean()),
                "l0_drop_below_0.5": float((il[surv] < 0.5).mean()),
            }
        res["by_size"][lab] = d
    out_path = Path(args.out)
    save_json(out_path, res)

    print(f"=== rows={len(short)} (ALL GT, no filter) ===")
    print(f"overall: ie<0.5 = {res['overall']['n_ie_lt_0.5']}/{len(short)} "
          f"({res['overall']['ie_fail_rate'] * 100:.1f}%)")
    print(f"{'bin':10s} {'n':>7s} {'ie<0.5':>8s} {'fail%':>7s} {'med_ie':>7s} "
          f"{'mode_w':>8s} {'mode_h':>8s} {'pre_drop%':>9s} {'l0_drop%':>9s}")
    for lab in slab:
        d = res["by_size"][lab]
        if d is None:
            continue
        sv = d.get("survivors", {})
        print(f"{lab:10s} {d['n']:7d} {d['n_ie_lt_0.5']:8d} {d['ie_fail_rate'] * 100:6.1f}% "
              f"{d['median_ie']:7.3f} {d['enc_all_rows']['median_mode_w']:+8.3f} "
              f"{d['enc_all_rows']['median_mode_h']:+8.3f} "
              f"{sv.get('pre_drop_below_0.5', 0) * 100:8.1f}% "
              f"{sv.get('l0_drop_below_0.5', 0) * 100:8.1f}%")
    print("wrote", out_path)


if __name__ == "__main__":
    main()
