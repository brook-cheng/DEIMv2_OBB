#!/usr/bin/env python3
"""Stage-2 report builder from eval summary (+ optional YOLO reference)."""
from __future__ import annotations
from pathlib import Path as _Path
_PROJ = _Path(__file__).resolve().parents[4]
OUT_ROOT = _PROJ / 'out' / 'deim_optimization' / 'stage2'

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
EVAL = OUT_ROOT / "eval" / "summary.json"
YOLO = OUT_ROOT / "yolo_ref" / "metrics.json"
OUT = OUT_ROOT / "stage2_report.md"


def fmt(v, nd=4):
    return "n/a" if v is None or v != v else f"{v:.{nd}f}"


def main():
    s = json.loads(EVAL.read_text(encoding="utf-8"))
    views = s["views"]
    classes = list(views["D1_net"]["per_class"].keys())
    lines = ["# 阶段 2：DEIM-L-1280 全量业务验证集三空间评测", "",
             f"验证集：`jyz/val`，{s['images']} 张图（缺标 {s['missing_labels']} 张）。",
             "同一份 1280 网络空间原始预测，分别按三种坐标口径与 GT 比较。", "",
             "## 1. 总体 mAP", "",
             "| 评测空间 | mAP50 | mAP75 | mAP50-95 | 说明 |",
             "|---|---|---|---|---|",
             f"| D1 网络空间（模型能力） | {fmt(views['D1_net']['mAP50'])} | {fmt(views['D1_net']['mAP75'])} | {fmt(views['D1_net']['mAP50_95'])} | 预测与 GT 均在 1280 拉伸空间 |",
             f"| D2-a 原图 + 当前映射 | {fmt(views['D2a_current']['mAP50'])} | {fmt(views['D2a_current']['mAP75'])} | {fmt(views['D2a_current']['mAP50_95'])} | 生产现状（θ 保持、宽高缩放） |",
             f"| D2-b 原图 + 候选映射 | {fmt(views['D2b_candidate']['mAP50'])} | {fmt(views['D2b_candidate']['mAP75'])} | {fmt(views['D2b_candidate']['mAP50_95'])} | 角点逆变换后重拟合 |"]
    if YOLO.exists():
        y = json.loads(YOLO.read_text(encoding="utf-8"))["results_dict"]
        lines.append(f"| YOLOv11-OBB 参考（letterbox） | {fmt(y.get('metrics/mAP50(B)'))} | n/a | {fmt(y.get('metrics/mAP50-95(B)'))} | 同 val，源图坐标；不同预处理，仅参考 |")
    lines += ["", "**差值**：",
              f"- 几何转换总代价（D1−D2a）：mAP50 {fmt(views['D1_net']['mAP50'] - views['D2a_current']['mAP50'])}，"
              f"mAP50-95 {fmt(views['D1_net']['mAP50_95'] - views['D2a_current']['mAP50_95'])}",
              f"- 候选映射潜在回收（D2b−D2a）：mAP50 {fmt(views['D2b_candidate']['mAP50'] - views['D2a_current']['mAP50'])}，"
              f"mAP50-95 {fmt(views['D2b_candidate']['mAP50_95'] - views['D2a_current']['mAP50_95'])}", ""]

    lines += ["## 2. 逐类 AP50（D1 / D2a / D2b）", "",
              "| 类别 | GT数 | D1 网络空间 | D2a 当前映射 | D2b 候选映射 | D1−D2a | D2b−D2a |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for c in classes:
        a = views["D1_net"]["per_class"][c]
        b = views["D2a_current"]["per_class"].get(c, {})
        d = views["D2b_candidate"]["per_class"].get(c, {})
        lines.append(f"| {c} | {a['n_gt']} | {fmt(a['ap50'])} | {fmt(b.get('ap50'))} | {fmt(d.get('ap50'))} | "
                     f"{fmt(a['ap50'] - b.get('ap50', float('nan')))} | "
                     f"{fmt(d.get('ap50', float('nan')) - b.get('ap50', float('nan')))} |")

    lines += ["", "## 3. 操作点 P/R（score≥0.25, IoU50）", "",
              "| 类别 | D2a P | D2a R | D2b P | D2b R |", "|---|---:|---:|---:|---:|"]
    for c in classes:
        b = views["D2a_current"]["per_class"].get(c, {}).get("pr_at_0.25", {})
        d = views["D2b_candidate"]["per_class"].get(c, {}).get("pr_at_0.25", {})
        lines.append(f"| {c} | {fmt(b.get('precision'),3)} | {fmt(b.get('recall'),3)} | "
                     f"{fmt(d.get('precision'),3)} | {fmt(d.get('recall'),3)} |")

    lines += ["", "## 4. 匹配框几何误差（IoU≥0.5 匹配，源空间）", "",
              "| 类别 | D2a 角度中位 | D2b 角度中位 | D2a 中心误差(归一) | D2b 中心误差(归一) |",
              "|---|---:|---:|---:|---:|"]
    for c in classes:
        gb = views["D2a_current"]["per_class"].get(c, {}).get("geometry", {})
        gd = views["D2b_candidate"]["per_class"].get(c, {}).get("geometry", {})
        lines.append(f"| {c} | {fmt(gb.get('angle_err_deg', {}).get('median'),2)} | "
                     f"{fmt(gd.get('angle_err_deg', {}).get('median'),2)} | "
                     f"{fmt(gb.get('center_err_norm', {}).get('median'),4)} | "
                     f"{fmt(gd.get('center_err_norm', {}).get('median'),4)} |")

    lines += ["", "## 5. 读法", "",
              "- D1 是模型在训练表示空间里的能力上限；D1 与 D2a 的差 = 几何转换+前向重拟合带来的损失。",
              "- D2b 是候选逆映射；它与 D2a 的差 = 修当前逆映射的潜在收益（不是必然可上线的修复）。",
              "- 若 D2a 与 D2b 差距很小但 D1 明显更高，说明主要损失来自训练前向表示（非等比拉伸 + 重拟合），仅改推理映射不够。",
              "- 若 D1 本身就很低，说明限制在模型能力，应先改模型/数据。", ""]
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print("written", OUT)


if __name__ == "__main__":
    main()
