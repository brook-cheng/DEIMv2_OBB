#!/usr/bin/env python3
"""Stage-1 decisive check: does the inverse mapping reconstruct the geometric inverse?

Target = inverse of the network-space OBB rectangle = a parallelogram in source space
(obtained by inverse-scaling the net rectangle's 4 corners).
Compare current postprocessor rectangle vs candidate corner-inverse+refit rectangle
against that parallelogram. This isolates inverse-mapping consistency from the
inevitable forward OBB-refit representation loss.
"""
from __future__ import annotations
from pathlib import Path as _Path
_PROJ = _Path(__file__).resolve().parents[4]
OUT_ROOT = _PROJ / 'out' / 'deim_optimization' / 'stage1'

import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

ROUND = OUT_ROOT
OUT = ROUND / "stage1_roundtrip"
PROD_REPO = Path("/mnt/d/cx/projects/01_DigitalSurveryCv2D/code/dl_momvc_v2")
sys.path.insert(0, str(PROD_REPO / "third_party" / "deimv2_obb"))
from engine.deim.obb_geometry import affine_obb, xywhr_to_xyxyxyxy, xyxyxyxy_to_xywhr  # noqa: E402

DST = 1280
RATIOS = [1.0, 1.1, 1.2, 1.5, 2.0, 5.0]
ANGLES = [0, 15, 30, 45, 60, 75, 89, 90, 120, 150, 179]
LONG_SIDES = [24.0, 64.0, 160.0]
CENTERS = [(0.5, 0.5), (0.25, 0.70)]
VAL_RATIOS = [1.0, 0.144, 0.305, 0.379, 0.476, 0.594, 0.823, 2.424]  # 1.0 = isotropic control


def area(p):
    x, y = p[:, 0], p[:, 1]
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2.0)


def iou(a, b):
    aa, ab = area(a), area(b)
    if aa <= 0 or ab <= 0:
        return 0.0
    try:
        inter, _ = cv2.intersectConvexConvex(np.asarray(a, np.float32), np.asarray(b, np.float32))
    except cv2.error:
        return 0.0
    u = aa + ab - float(inter)
    return float(inter) / u if u > 0 else 0.0


def np32(t):
    return t.detach().cpu().numpy().astype(np.float64)


def main():
    rows = []
    idx = 0
    for ratio in VAL_RATIOS:
        h_src = 3000
        w_src = max(400, int(round(h_src * ratio)))
        sx, sy = DST / w_src, DST / h_src
        anis = max(sx / sy, sy / sx)
        for box_ratio in RATIOS:
            for scale in LONG_SIDES:
                w_obj = scale
                h_obj = scale / box_ratio
                for deg in ANGLES:
                    for cxf, cyf in CENTERS:
                        idx += 1
                        src = torch.tensor([[cxf * w_src, cyf * h_src, w_obj, h_obj,
                                             math.radians(deg)]], dtype=torch.float64)
                        net = affine_obb(src, sx=sx, sy=sy)
                        net_poly = np32(xywhr_to_xyxyxyxy(net)[0])
                        # exact geometric inverse target (parallelogram)
                        target = net_poly.copy()
                        target[:, 0] /= sx
                        target[:, 1] /= sy

                        # current postprocessor mapping
                        cur = net.clone()
                        cur[:, 0] *= w_src / DST
                        cur[:, 1] *= h_src / DST
                        cur[:, 2] *= w_src / DST
                        cur[:, 3] *= h_src / DST
                        cur_poly = np32(xywhr_to_xyxyxyxy(cur)[0])

                        # candidate: inverse-scale corners then refit
                        cand = xyxyxyxy_to_xywhr(torch.tensor(target[None, ...], dtype=torch.float64))
                        cand_poly = np32(xywhr_to_xyxyxyxy(cand)[0])

                        rows.append({
                            "idx": idx, "src_aspect_wh": ratio, "anisotropy": anis,
                            "box_aspect": box_ratio, "long_side": scale, "angle_deg": deg,
                            "current_iou_vs_inverse_target": iou(cur_poly, target),
                            "candidate_iou_vs_inverse_target": iou(cand_poly, target),
                            "current_corner_rms_px": float(np.sqrt(((cur_poly - target) ** 2).sum(axis=1).mean())),
                            "candidate_corner_rms_px": float(np.sqrt(((cand_poly - target) ** 2).sum(axis=1).mean())),

                        })

    def stat(v):
        a = np.asarray(v, dtype=np.float64)
        return {"n": int(a.size), "median": float(np.median(a)), "mean": float(a.mean()),
                "p05": float(np.percentile(a, 5)), "p95": float(np.percentile(a, 95))}

    groups = defaultdict(list)
    for r in rows:
        groups["all"].append(r)
        groups[f"anis_{r['anisotropy']:.2f}"].append(r)
        groups[f"src_aspect_{r['src_aspect_wh']:.3f}"].append(r)
        a = r["angle_deg"]
        if a in (0, 90):
            groups["angle_axis"].append(r)
        elif a in (89, 179):
            groups["angle_near_axis"].append(r)
        else:
            groups["angle_rotated"].append(r)

    report = {}
    for k, rs in groups.items():
        report[k] = {
            "n": len(rs),
            "current_iou": stat([r["current_iou_vs_inverse_target"] for r in rs]),
            "candidate_iou": stat([r["candidate_iou_vs_inverse_target"] for r in rs]),
            "current_rms": stat([r["current_corner_rms_px"] for r in rs]),
            "candidate_rms": stat([r["candidate_corner_rms_px"] for r in rs]),
        }
    with (OUT / "inverse_target_cases.csv").open("w", newline="", encoding="utf-8-sig") as f_csv:
        w_csv = csv.DictWriter(f_csv, fieldnames=list(rows[0].keys()))
        w_csv.writeheader()
        w_csv.writerows(rows)
    report["all_excluding_isotropic_control"] = {
        "n": len([r for r in rows if r["src_aspect_wh"] != 1.0]),
        "current_iou": stat([r["current_iou_vs_inverse_target"] for r in rows if r["src_aspect_wh"] != 1.0]),
        "candidate_iou": stat([r["candidate_iou_vs_inverse_target"] for r in rows if r["src_aspect_wh"] != 1.0]),
        "current_rms": stat([r["current_corner_rms_px"] for r in rows if r["src_aspect_wh"] != 1.0]),
        "candidate_rms": stat([r["candidate_corner_rms_px"] for r in rows if r["src_aspect_wh"] != 1.0]),
    }
    (OUT / "inverse_target_summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = ["# 阶段 1 决定性检验：后处理是否构成严谨逆映射", "",
             "目标（inverse target）= 网络空间 OBB 矩形四角点经 x/y 反比例缩放后的平行四边形（严格几何逆）。",
             "比较当前后处理矩形、候选角点逆变换重拟合矩形与该平行四边形的重合度。", "",
             "| 分组 | n | 当前 IoU median[p5] | 候选 IoU median[p5] | 当前角点 RMS(px) | 候选角点 RMS(px) |",
             "|---|---:|---|---:|---:|---:|"]
    for k in ["all", "angle_axis", "angle_near_axis", "angle_rotated"] + \
             [f"src_aspect_{r:.3f}" for r in VAL_RATIOS]:
        if k not in report:
            continue
        v = report[k]
        lines.append(f"| {k} | {v['n']} | {v['current_iou']['median']:.4f}[{v['current_iou']['p05']:.4f}] | "
                     f"{v['candidate_iou']['median']:.4f}[{v['candidate_iou']['p05']:.4f}] | "
                     f"{v['current_rms']['median']:.2f} | {v['candidate_rms']['median']:.2f} |")
    lines += ["", "若当前后处理是严谨逆映射，其 IoU 应接近候选；若明显偏低，说明当前映射与训练几何不一致。", ""]
    (OUT / "inverse_target_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print("cases:", len(rows))


if __name__ == "__main__":
    main()
