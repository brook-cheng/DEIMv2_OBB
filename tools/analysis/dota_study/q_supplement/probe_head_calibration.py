"""Probe calibration: compare the linear probe against the real MLP head (head0).

User's criterion: test on >=32px objects, where the detector works well.
  - If the linear probe is BETTER THAN or COMPARABLE TO head0, the probe is a
    valid measurement instrument for output's readable information.
  - If the probe is much WORSE than head0, the probe is too weak a tool and its
    small-object failure cannot be used to conclude "output lacks information".

Key control: head0 was TRAINED on the fgl target (raw GT representation), while
the probe was fitted on the diagnostic target (matched representation). So we
report BOTH:
  (a) head0 error vs diagnostic target (same yardstick as the probe) -- fair
      for calibration of the readout instrument;
  (b) head0 error vs fgl target (what it was actually trained on) -- shows how
      much of (a) is a target-definition mismatch (near-square w/h swap).

No training, no weight change. Reuses:
  out/dota_study/q_supplement/v2_probe_by_size.json (probe MAE by size)
  out/dota_study/l0_vis/v2_deltas.npz (probe_pred/target/row_idx)
  out/dota_study/l0_vis/l0_vis_val_full.npz (distance/pre_box/gt_box)

Outputs: out/dota_study/q_supplement/probe_head_calibration.json
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path("/mnt/d/cx/thired/deimv2_daod")
sys.path.insert(0, str(REPO / "tools/analysis/dota_study/l0_vis"))
from common import match_gt  # noqa: E402

OUT = REPO / "out/dota_study/q_supplement"
VAL = REPO / "out/dota_study/l0_vis/l0_vis_val_full.npz"
DELTAS = REPO / "out/dota_study/l0_vis/v2_deltas.npz"
PROBE_JSON = OUT / "v2_probe_by_size.json"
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


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = np.load(DELTAS, allow_pickle=True)
    z = np.load(VAL, allow_pickle=True)
    row_idx = d["row_idx"]
    tgt_w, tgt_h = d["target_w"], d["target_h"]          # diagnostic targets
    probe_w, probe_h = d["probe_pred_w"], d["probe_pred_h"]
    pr = np.asarray(z["pre_box"], dtype=np.float64)[row_idx]
    gt_raw = np.asarray(z["gt_box"], dtype=np.float64)[row_idx]
    dist = np.asarray(z["distance"], dtype=np.float64)[row_idx]
    gt_m, _ = match_gt(pr, gt_raw)
    short = np.minimum(gt_m[:, 2], gt_m[:, 3]) * 1024.0

    # head0 decoded mode (same units as diagnostic target, per v2_probe.py:262-265)
    head_w = dist[:, 0] + dist[:, 2]
    head_h = dist[:, 1] + dist[:, 3]
    # fgl targets (what head0 was actually trained against: raw GT representation)
    fgl_w = S * (gt_raw[:, 2] / pr[:, 2] - 1.0)
    fgl_h = S * (gt_raw[:, 3] / pr[:, 3] - 1.0)

    sidx = bin_idx(short, SIZE_EDGES)
    slab = bin_labels(SIZE_EDGES)
    probe_json = json.loads(PROBE_JSON.read_text(encoding="utf-8"))

    res = {
        "purpose": ("calibrate the linear probe against the real MLP head: if the probe is "
                    "better than or comparable to head0 on >=32px objects, it is a valid "
                    "readout instrument; if much worse, its small-object failure is not "
                    "evidence that output lacks information"),
        "caveat": ("head0 was trained on fgl targets (raw GT rep), probe fitted on diagnostic "
                   "targets (matched rep). Both comparisons reported."),
        "formula": {"diagnostic_target": "S*(GT_matched/pre - 1)", "fgl_target": "S*(GT_raw/pre - 1)",
                    "head_mode": "distance[d0]+distance[d2] / [d1]+[d3]", "S": S},
        "by_size": {},
    }
    for i, lab in enumerate(slab):
        m = sidx == i
        if not m.any():
            res["by_size"][lab] = None
            continue
        mae = lambda a, b: float(np.abs(a[m] - b[m]).mean())
        pw = probe_json["dims"]["mode_w"]["by_size"][lab]
        ph = probe_json["dims"]["mode_h"]["by_size"][lab]
        res["by_size"][lab] = {
            "n": int(m.sum()),
            "probe_mae_w": pw["mae_probe"] if pw else None,
            "probe_mae_h": ph["mae_probe"] if ph else None,
            "head0_mae_vs_diagnostic_w": mae(head_w, tgt_w),
            "head0_mae_vs_diagnostic_h": mae(head_h, tgt_h),
            "head0_mae_vs_fgl_w": mae(head_w, fgl_w),
            "head0_mae_vs_fgl_h": mae(head_h, fgl_h),
            "head0_better_than_probe_diag_w": bool(mae(head_w, tgt_w) < (pw["mae_probe"] if pw else 1e9)),
            "head0_better_than_probe_diag_h": bool(mae(head_h, tgt_h) < (ph["mae_probe"] if ph else 1e9)),
        }

    # summary judgement on >=32px (the user's specified regime)
    big = res["by_size"][">=32"]
    def cmp(field_probe, field_head):
        return (big[field_probe] - big[field_head]) / max(big[field_probe], 1e-9)
    res["calibration_ge32px"] = {
        "probe_vs_head0_diag_w": cmp("probe_mae_w", "head0_mae_vs_diagnostic_w"),
        "probe_vs_head0_diag_h": cmp("probe_mae_h", "head0_mae_vs_diagnostic_h"),
        "interpretation": ("positive = probe better (lower MAE) than head0; the probe is at "
                           "least as strong a readout as the real head, so its small-object "
                           "failure is informative about output content"),
    }
    save_json(OUT / "probe_head_calibration.json", res)

    print("=== probe vs head0 calibration (MAE, same diagnostic target) ===")
    print(f"{'bin':10s} {'n':>7s} {'probe_w':>8s} {'head_w':>8s} {'probe_h':>8s} {'head_h':>8s} "
          f"{'head_fgl_w':>10s} {'head_fgl_h':>10s}")
    for lab in slab:
        d2 = res["by_size"][lab]
        if d2 is None:
            continue
        print(f"{lab:10s} {d2['n']:7d} {d2['probe_mae_w']:8.4f} {d2['head0_mae_vs_diagnostic_w']:8.4f} "
              f"{d2['probe_mae_h']:8.4f} {d2['head0_mae_vs_diagnostic_h']:8.4f} "
              f"{d2['head0_mae_vs_fgl_w']:10.4f} {d2['head0_mae_vs_fgl_h']:10.4f}")
    print("\n=== calibration >=32px ===", json.dumps(res["calibration_ge32px"], ensure_ascii=False))
    print("wrote", OUT / "probe_head_calibration.json")


if __name__ == "__main__":
    main()
