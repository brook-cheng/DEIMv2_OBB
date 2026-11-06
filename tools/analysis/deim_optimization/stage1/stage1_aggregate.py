#!/usr/bin/env python3
"""Control-excluded aggregates for the Stage-1 report."""
from __future__ import annotations
from pathlib import Path as _Path
_PROJ = _Path(__file__).resolve().parents[4]
OUT_ROOT = _PROJ / 'out' / 'deim_optimization' / 'stage1'

import csv
import json
from pathlib import Path

import numpy as np

OUT = OUT_ROOT / "stage1_roundtrip"


def med(v):
    a = np.asarray(v, dtype=np.float64)
    return {"n": int(a.size), "median": float(np.median(a)), "p05": float(np.percentile(a, 5))}


main = list(csv.DictReader((OUT / "cases.csv").open(encoding="utf-8-sig")))
inv = list(csv.DictReader((OUT / "inverse_target_cases.csv").open(encoding="utf-8-sig")))
f = lambda r, k: float(r[k])

main_nc = [r for r in main if abs(f(r, "src_aspect_wh") - 1.0) > 1e-6]
inv_nc = [r for r in inv if abs(f(r, "src_aspect_wh") - 1.0) > 1e-6]

res = {
    "main_total": len(main), "main_excluding_isotropic": len(main_nc),
    "inverse_total": len(inv), "inverse_excluding_isotropic": len(inv_nc),
    "main": {
        "current_iou_vs_src": med([f(r, "current_poly_iou_vs_src") for r in main_nc]),
        "candidate_iou_vs_src": med([f(r, "candidate_poly_iou_vs_src") for r in main_nc]),
        "forward_refit_loss": med([1 - f(r, "train_refit_iou_vs_quad") for r in main_nc]),
        "current_angle_err": med([f(r, "current_angle_err_deg") for r in main_nc]),
        "candidate_angle_err": med([f(r, "candidate_angle_err_deg") for r in main_nc]),
    },
    "inverse": {
        "current_iou_vs_inverse_target": med([f(r, "current_iou_vs_inverse_target") for r in inv_nc]),
        "candidate_iou_vs_inverse_target": med([f(r, "candidate_iou_vs_inverse_target") for r in inv_nc]),
        "current_corner_rms": med([f(r, "current_corner_rms_px") for r in inv_nc]),
        "candidate_corner_rms": med([f(r, "candidate_corner_rms_px") for r in inv_nc]),
    },
}
(OUT / "control_excluded_aggregates.json").write_text(json.dumps(res, ensure_ascii=False, indent=2),
                                                      encoding="utf-8")
print(json.dumps(res, ensure_ascii=False, indent=2))
