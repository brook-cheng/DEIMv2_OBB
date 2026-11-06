#!/usr/bin/env python3
"""Stage-1 supplement: breakdown of round-trip results by source aspect, angle and box shape."""
from __future__ import annotations
from pathlib import Path as _Path
_PROJ = _Path(__file__).resolve().parents[4]
OUT_ROOT = _PROJ / 'out' / 'deim_optimization' / 'stage1'

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROUND = OUT_ROOT
SRC = ROUND / "stage1_roundtrip" / "cases.csv"


def stat(vals):
    a = np.asarray(vals, dtype=np.float64)
    return {"n": int(a.size), "median": float(np.median(a)), "p05": float(np.percentile(a, 5)),
            "p95": float(np.percentile(a, 95))}


def main():
    rows = list(csv.DictReader(SRC.open(encoding="utf-8-sig")))
    for r in rows:
        for k in ("src_aspect_wh", "anisotropy", "box_aspect", "angle_deg",
                  "current_poly_iou_vs_src", "candidate_poly_iou_vs_src",
                  "current_angle_err_deg", "candidate_angle_err_deg",
                  "current_vs_candidate_iou", "train_refit_iou_vs_quad"):
            r[k] = float(r[k])
    print(f"cases={len(rows)}")

    def summarize(rs):
        return {
            "n": len(rs),
            "cur_iou": stat([r["current_poly_iou_vs_src"] for r in rs]),
            "cand_iou": stat([r["candidate_poly_iou_vs_src"] for r in rs]),
            "cur_vs_cand": stat([r["current_vs_candidate_iou"] for r in rs]),
            "cur_ang": stat([r["current_angle_err_deg"] for r in rs]),
            "cand_ang": stat([r["candidate_angle_err_deg"] for r in rs]),
            "refit_loss": stat([1 - r["train_refit_iou_vs_quad"] for r in rs]),
        }

    groups = defaultdict(list)
    for r in rows:
        groups[f"src_aspect_q_src_aspect={r['src_aspect_wh']:.3f}"].append(r)
        a = r["angle_deg"]
        if a in (0.0, 90.0):
            groups["angle=axis_aligned(0/90)"].append(r)
        elif a in (89.0, 179.0):
            groups["angle=near_axis(89/179)"].append(r)
        else:
            groups["angle=rotated(15-75,120,150)"].append(r)
        if r["box_aspect"] <= 1.2:
            groups["box=near_square(<=1.2)"].append(r)
        elif r["box_aspect"] < 2.0:
            groups["box=moderate(1.2-2)"].append(r)
        else:
            groups["box=elongated(>=2)"].append(r)

    report = {k: summarize(v) for k, v in groups.items()}
    (ROUND / "stage1_roundtrip" / "breakdown.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = ["# 阶段 1 补充拆分（按业务图像宽高比 / 角度 / 框形状）", "",
             "| 分组 | n | 当前 IoU median[p5] | 候选 IoU median[p5] | 当前 vs 候选 median | 当前角差 median | 候选角差 median | 前向重拟合损失 median |",
             "|---|---:|---|---:|---:|---:|---:|---:|"]
    order = [k for k in report if k.startswith("src_aspect_q")] + [
        "angle=axis_aligned(0/90)", "angle=near_axis(89/179)", "angle=rotated(15-75,120,150)",
        "box=near_square(<=1.2)", "box=moderate(1.2-2)", "box=elongated(>=2)"]
    for k in order:
        if k not in report:
            continue
        v = report[k]
        lines.append(f"| {k} | {v['n']} | {v['cur_iou']['median']:.4f}[{v['cur_iou']['p05']:.4f}] | "
                     f"{v['cand_iou']['median']:.4f}[{v['cand_iou']['p05']:.4f}] | "
                     f"{v['cur_vs_cand']['median']:.4f} | {v['cur_ang']['median']:.2f}° | "
                     f"{v['cand_ang']['median']:.2f}° | {v['refit_loss']['median']:.4f} |")
    lines += ["", "注：当前映射对轴对齐框是精确的；误差随旋转角与各向异性增大。候选路径改变了 net 角度（几何逆变换后重拟合），",
              "因此其误差上限主要来自训练前向 OBB 重拟合损失，而不是后处理实现。", ""]
    (ROUND / "stage1_roundtrip" / "breakdown.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
