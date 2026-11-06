#!/usr/bin/env python3
"""Stage 1: DEIM OBB geometry round-trip (CPU-only, no model, no training).

For synthetic OBBs placed in source images whose aspect ratios come from the real
jyz/val images, compare three geometric paths at 1280x1280 input:

  A. exact affine: source quad -> anisotropic scale -> inverse scale/refit
  B. forward training representation: fitted 1280 OBB from affine_obb
  C. current inference postprocessor mapping (cx/w by W/1280, cy/h by H/1280, theta kept)
  D. candidate inverse: fitted 1280 OBB corners -> inverse scale -> refit in source coords

Outputs: cases.csv, summary.json, summary.md (and a compact visual check png).
"""
from __future__ import annotations
from pathlib import Path as _Path
_PROJ = _Path(__file__).resolve().parents[4]
OUT_ROOT = _PROJ / 'out' / 'deim_optimization' / 'stage1'

import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

ROUND = OUT_ROOT
OUT = ROUND / "stage1_roundtrip"
OUT.mkdir(parents=True, exist_ok=True)

PROD_REPO = Path("/mnt/d/cx/projects/01_DigitalSurveryCv2D/code/dl_momvc_v2")
DATA_ROOT = Path("/mnt/d/project_data/model_test/deimv2_obb_train_data/jyz")
GEOM_ROOT = PROD_REPO / "third_party/deimv2_obb"
sys.path.insert(0, str(GEOM_ROOT))

from engine.deim.obb_geometry import (  # noqa: E402
    affine_obb,
    xywhr_to_xyxyxyxy,
    xyxyxyxy_to_xywhr,
)

DST = 1280
RATIOS = [1.0, 1.1, 1.2, 1.5, 2.0, 5.0]           # OBB long/short side
ANGLES = [0, 15, 30, 45, 60, 75, 89, 90, 120, 150, 179]
LONG_SIDES = [24.0, 64.0, 160.0]                   # source pixels
CENTERS = [(0.5, 0.5), (0.25, 0.70)]


def poly_area(p: np.ndarray) -> float:
    x, y = p[:, 0], p[:, 1]
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2.0)


def poly_iou(a: np.ndarray, b: np.ndarray) -> float:
    aa, ab = poly_area(a), poly_area(b)
    if aa <= 0 or ab <= 0:
        return 0.0
    try:
        inter, _ = cv2.intersectConvexConvex(np.asarray(a, np.float32), np.asarray(b, np.float32))
    except cv2.error:
        return 0.0
    union = aa + ab - float(inter)
    return float(inter) / union if union > 0 else 0.0


def poly_center(p: np.ndarray) -> np.ndarray:
    return p.mean(axis=0)


def angle_err_deg(a: float, b: float) -> float:
    d = abs(((a - b) + math.pi / 2) % math.pi - math.pi / 2)
    return math.degrees(d)


def to_np(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().numpy().astype(np.float64)


def val_image_sizes() -> list[tuple[int, int]]:
    sizes = []
    for p in sorted((DATA_ROOT / "images" / "val").rglob("*")):
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
            try:
                with Image.open(p) as im:
                    sizes.append(im.size)  # (w, h)
            except Exception:
                continue
    if not sizes:
        raise SystemExit("no readable jyz/val images")
    return sizes


def quantile_ratios(sizes: list[tuple[int, int]]) -> list[dict]:
    ratios = np.array([w / h for w, h in sizes], dtype=np.float64)
    out = []
    for q in (0, 5, 25, 50, 75, 95, 100):
        out.append({"q": q, "w_over_h": float(np.percentile(ratios, q))})
    # dedupe near-identical values
    dedup = []
    for r in out:
        if not dedup or abs(r["w_over_h"] - dedup[-1]["w_over_h"]) > 1e-4:
            dedup.append(r)
    # isotropic control: source W/H == 1.0 (no anisotropic resize)
    if not any(abs(r["w_over_h"] - 1.0) <= 1e-4 for r in dedup):
        dedup.append({"q": "control", "w_over_h": 1.0})
    return dedup


def main() -> None:
    sizes = val_image_sizes()
    ratios = quantile_ratios(sizes)
    print(f"jyz/val readable images: {len(sizes)}; aspect(W/H) quantiles:")
    for r in ratios:
        print(f"  q{r['q']:>3}: {r['w_over_h']:.4f}")

    rows = []
    case_id = 0
    for rq in ratios:
        ratio = rq["w_over_h"]
        h_src = 3000
        w_src = max(400, int(round(h_src * ratio)))
        sx, sy = DST / w_src, DST / h_src
        anisotropy = max(sx / sy, sy / sx)
        for box_ratio in RATIOS:
            short = 1.0
            long_side = box_ratio
            for scale in LONG_SIDES:
                w_obj, h_obj = scale * long_side / box_ratio, scale / box_ratio
                if w_obj > w_src * 0.8 or h_obj > h_src * 0.8:
                    continue
                for deg in ANGLES:
                    theta = math.radians(deg)
                    for cxf, cyf in CENTERS:
                        case_id += 1
                        src = torch.tensor([[cxf * w_src, cyf * h_src, w_obj, h_obj, theta]],
                                           dtype=torch.float64)
                        src_poly = to_np(xywhr_to_xyxyxyxy(src)[0])

                        # A. exact quad forward/inverse (no OBB refit after transform)
                        net_poly_raw = src_poly.copy()
                        net_poly_raw[:, 0] *= sx
                        net_poly_raw[:, 1] *= sy
                        back_poly = net_poly_raw.copy()
                        back_poly[:, 0] /= sx
                        back_poly[:, 1] /= sy
                        exact_iou = poly_iou(src_poly, back_poly)

                        # B. training representation: affine_obb refit at 1280
                        net_box = affine_obb(src, sx=sx, sy=sy)  # (1,5) in 1280 coords
                        net_poly_fit = to_np(xywhr_to_xyxyxyxy(net_box)[0])
                        fit_iou_vs_raw = poly_iou(net_poly_raw, net_poly_fit)

                        # C. current postprocessor mapping
                        cur = net_box.clone()
                        cur[:, 0] *= w_src / DST
                        cur[:, 1] *= h_src / DST
                        cur[:, 2] *= w_src / DST
                        cur[:, 3] *= h_src / DST
                        cur_poly = to_np(xywhr_to_xyxyxyxy(cur)[0])

                        # D. candidate: inverse-scale corners then refit in source coords
                        inv_poly = net_poly_fit.copy()
                        inv_poly[:, 0] /= sx
                        inv_poly[:, 1] /= sy
                        cand = xyxyxyxy_to_xywhr(torch.tensor(inv_poly[None, ...], dtype=torch.float64))
                        cand_poly = to_np(xywhr_to_xyxyxyxy(cand)[0])

                        diag = math.hypot(w_src, h_src)
                        src_c = poly_center(src_poly)
                        cur_c = poly_center(cur_poly)
                        cand_c = poly_center(cand_poly)
                        src_a = poly_area(src_poly)
                        cur_a = poly_area(cur_poly)
                        cand_a = poly_area(cand_poly)
                        rows.append({
                            "case_id": case_id,
                            "val_aspect_quantile": rq["q"], "src_aspect_wh": round(ratio, 6),
                            "src_w": w_src, "src_h": h_src, "sx": sx, "sy": sy,
                            "anisotropy": anisotropy,
                            "box_aspect": box_ratio, "long_side_src_px": scale,
                            "angle_deg": deg, "center_x_frac": cxf, "center_y_frac": cyf,
                            "exact_quad_iou": exact_iou,
                            "train_refit_iou_vs_quad": fit_iou_vs_raw,
                            "current_poly_iou_vs_src": poly_iou(src_poly, cur_poly),
                            "candidate_poly_iou_vs_src": poly_iou(src_poly, cand_poly),
                            "current_vs_candidate_iou": poly_iou(cur_poly, cand_poly),
                            "current_center_err_px": float(np.linalg.norm(cur_c - src_c)),
                            "candidate_center_err_px": float(np.linalg.norm(cand_c - src_c)),
                            "current_center_err_norm": float(np.linalg.norm(cur_c - src_c) / diag),
                            "candidate_center_err_norm": float(np.linalg.norm(cand_c - src_c) / diag),
                            "current_angle_err_deg": angle_err_deg(float(cur[0, 4]), float(src[0, 4])),
                            "candidate_angle_err_deg": angle_err_deg(float(cand[0, 4]), float(src[0, 4])),
                            "current_angle_err_vs_net_deg": angle_err_deg(float(cur[0, 4]), float(net_box[0, 4])),
                            "candidate_angle_err_vs_net_deg": angle_err_deg(float(cand[0, 4]), float(net_box[0, 4])),
                            "current_area_ratio": cur_a / max(1e-12, src_a),
                            "candidate_area_ratio": cand_a / max(1e-12, src_a),
                            "current_aspect_ratio": max(cur[0, 2].item(), cur[0, 3].item()) /
                                                    max(1e-12, min(cur[0, 2].item(), cur[0, 3].item())),
                            "candidate_aspect_ratio": max(cand[0, 2].item(), cand[0, 3].item()) /
                                                      max(1e-12, min(cand[0, 2].item(), cand[0, 3].item())),
                            "src_aspect_long_short": box_ratio,
                        })

    with (OUT / "cases.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    def stat(vals):
        a = np.asarray(vals, dtype=np.float64)
        return {"n": int(a.size), "median": float(np.median(a)),
                "mean": float(a.mean()), "p05": float(np.percentile(a, 5)),
                "p95": float(np.percentile(a, 95)), "min": float(a.min()), "max": float(a.max())}

    def subset(rs):
        return {
            "n": len(rs),
            "exact_quad_iou": stat([r["exact_quad_iou"] for r in rs]),
            "train_refit_iou_vs_quad": stat([r["train_refit_iou_vs_quad"] for r in rs]),
            "current_poly_iou_vs_src": stat([r["current_poly_iou_vs_src"] for r in rs]),
            "candidate_poly_iou_vs_src": stat([r["candidate_poly_iou_vs_src"] for r in rs]),
            "current_vs_candidate_iou": stat([r["current_vs_candidate_iou"] for r in rs]),
            "current_center_err_px": stat([r["current_center_err_px"] for r in rs]),
            "candidate_center_err_px": stat([r["candidate_center_err_px"] for r in rs]),
            "current_angle_err_deg": stat([r["current_angle_err_deg"] for r in rs]),
            "candidate_angle_err_deg": stat([r["candidate_angle_err_deg"] for r in rs]),
            "current_area_ratio": stat([r["current_area_ratio"] for r in rs]),
            "candidate_area_ratio": stat([r["candidate_area_ratio"] for r in rs]),
        }

    buckets = {"square_src_aniso_1": [], "mild_1.0-1.3": [],
               "moderate_1.3-2.0": [], "strong_ge_2.0": [], "all": []}
    for r in rows:
        a = r["anisotropy"]
        buckets["all"].append(r)
        if a <= 1.0001:
            buckets["square_src_aniso_1"].append(r)
        elif a < 1.3:
            buckets["mild_1.0-1.3"].append(r)
        elif a < 2.0:
            buckets["moderate_1.3-2.0"].append(r)
        else:
            buckets["strong_ge_2.0"].append(r)
    # rotated, non-near-square OBBs (the risky regime)
    risky = [r for r in rows if r["box_aspect"] >= 1.2 and 10 <= r["angle_deg"] <= 80 and r["anisotropy"] > 1.0]
    buckets["rotated_risky(aspect>=1.2, 10-80deg)"] = risky

    summary = {
        "stage": "1_geometry_roundtrip",
        "date_local": __import__("datetime").datetime.now().isoformat(timespec="seconds"),
        "source_code_root": str(GEOM_ROOT),
        "jyz_val_images_scanned": len(sizes),
        "val_aspect_quantiles": ratios,
        "grid": {"box_aspects": RATIOS, "angles_deg": ANGLES,
                 "long_sides_src_px": LONG_SIDES, "centers": CENTERS, "dst": DST},
        "case_count": len(rows),
        "paths": {
            "exact_quad": "source quad -> x/y scale -> x/y inverse scale (should be ~1.0)",
            "train_refit_iou_vs_quad": "affine_obb refit at 1280 vs exact transformed quad (representation loss)",
            "current": "PostProcessor: cx/w*W/1280, cy/h*H/1280, theta kept",
            "candidate": "net OBB corners -> inverse x/y scale -> refit OBB in source coords",
        },
        "buckets": {k: subset(v) for k, v in buckets.items() if v},
    }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    def f(d, key, sub="median"):
        return f"{d[key][sub]:.4f}" if isinstance(d[key][sub], float) else str(d[key][sub])

    lines = [
        "# 阶段 1：DEIM OBB 训练/推理几何 round-trip（合成测试）", "",
        f"- 测试用例：**{len(rows)}**；jyz/val 图像宽高比 W/H 分位（%）：",
        "  " + ", ".join(f"q{r['q']}={r['w_over_h']:.3f}" for r in ratios),
        f"- 输入：{DST}×{DST} 方形拉伸；测试网格 长宽比 {RATIOS} × 角度 {ANGLES}° × 长边 {LONG_SIDES}px × 中心 {CENTERS}",
        "- 三条路径：exact（四边形精确往返）/ current（当前后处理）/ candidate（角点逆变换后重拟合）", "",
        "## 汇总（中位数[P5]）", "",
        "| 桶 | 用例 | exact 往返 IoU | 训练重拟合损失(1-IoU) | 当前 IoU | 候选 IoU | 当前角差 | 候选角差 | 当前中心误差(px) | 候选中心误差(px) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k, v in summary["buckets"].items():
        lines.append(
            f"| {k} | {v['n']} | {v['exact_quad_iou']['median']:.4f} | "
            f"{1-v['train_refit_iou_vs_quad']['median']:.4f} | "
            f"{v['current_poly_iou_vs_src']['median']:.4f}[{v['current_poly_iou_vs_src']['p05']:.4f}] | "
            f"{v['candidate_poly_iou_vs_src']['median']:.4f}[{v['candidate_poly_iou_vs_src']['p05']:.4f}] | "
            f"{v['current_angle_err_deg']['median']:.2f}° | {v['candidate_angle_err_deg']['median']:.2f}° | "
            f"{v['current_center_err_px']['median']:.2f} | {v['candidate_center_err_px']['median']:.2f} |")
    lines += ["", "## 关键判读", "",
              "- `exact` 桶若接近 1.0，说明几何数学本身没问题；偏差只会来自 OBB 重拟合或后处理实现。",
              "- `训练重拟合损失` 是训练/评估都不可避免的表示损失，不应算作推理 bug。",
              "- 若 `当前 IoU` 的系统性低于 `候选 IoU`，且角差也更大，说明当前后处理映射存在独立误差。",
              "- 若两者都低且接近，则主要限制来自 OBB 表示本身，应把优化方向放到模型或表示，而非改后处理。", "",
              "## 输出", "", f"- 逐用例：`{OUT / 'cases.csv'}`",
              f"- 机器汇总：`{OUT / 'summary.json'}`", ""]
    (OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")

    # Compact visualization: angle error and IoU vs anisotropy for the risky subset.
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        for name, key, color in [("current", "current_angle_err_deg", "tab:red"),
                                 ("candidate", "candidate_angle_err_deg", "tab:blue")]:
            xs = [r["anisotropy"] for r in risky]
            ys = [r[key] for r in risky]
            axes[0].scatter(xs, ys, s=6, alpha=0.35, label=name, c=color)
        axes[0].set_xlabel("anisotropy max(sx/sy, sy/sx)")
        axes[0].set_ylabel("angle error vs source (deg)")
        axes[0].set_title("Angle error (rotated, aspect>=1.2)")
        axes[0].legend()
        for name, key, color in [("current", "current_poly_iou_vs_src", "tab:red"),
                                 ("candidate", "candidate_poly_iou_vs_src", "tab:blue")]:
            xs = [r["anisotropy"] for r in risky]
            ys = [r[key] for r in risky]
            axes[1].scatter(xs, ys, s=6, alpha=0.35, label=name, c=color)
        axes[1].set_xlabel("anisotropy max(sx/sy, sy/sx)")
        axes[1].set_ylabel("polygon IoU vs source")
        axes[1].set_title("Polygon IoU (rotated, aspect>=1.2)")
        axes[1].legend()
        fig.tight_layout()
        fig.savefig(OUT / "angle_iou_vs_anisotropy.png", dpi=130)
        plt.close(fig)
    except Exception as e:  # noqa: BLE001
        print("plot skipped:", e)

    print(json.dumps({"cases": len(rows), "summary": str(OUT / "summary.json")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
