#!/usr/bin/env python3
"""Stage-2 report builder from five-view eval summary (+ optional YOLO reference)."""
from __future__ import annotations
from pathlib import Path as _Path
_PROJ = _Path(__file__).resolve().parents[4]
OUT_ROOT = _PROJ / 'out' / 'deim_optimization' / 'stage2'

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
EVAL = OUT_ROOT / "eval5" / "summary5.json"
YOLO = OUT_ROOT / "yolo_ref" / "metrics.json"
OUT = OUT_ROOT / "stage2_report.md"

VIEW_LABEL = {
    "D1_net": "D1 网络空间（训练式 GT）",
    "D1_exact": "D1x 网络空间（几何正确 GT）",
    "D2a_current": "D2a 原图 + 当前映射",
    "D2b_candidate": "D2b 原图 + 角点逆变换（仓库重拟合）",
    "D2c_properfit": "D2c 原图 + 角点逆变换（正规矩形拟合）",
}


def fmt(v, nd=4):
    return "n/a" if v is None or v != v else f"{v:.{nd}f}"


def main():
    s = json.loads(EVAL.read_text(encoding="utf-8"))
    views = s["views"]
    order = ["D1_net", "D1_exact", "D2a_current", "D2b_candidate", "D2c_properfit"]
    classes = list(views["D1_net"]["per_class"].keys())
    lines = ["# 阶段 2：DEIM-L-1280 全量业务验证集多视图评测", "",
             f"验证集：`jyz/val`，{s['images']} 张图（缺标 {s['missing_labels']} 张）。",
             "同一份 1280 网络空间原始预测，按不同 GT 定义/逆映射方式分别评测。", "",
             "## 1. 总体 mAP", "",
             "| 视图 | mAP50 | mAP75 | mAP50-95 |", "|---|---:|---:|---:|"]
    for v in order:
        d = views[v]
        lines.append(f"| {VIEW_LABEL[v]} | {fmt(d['mAP50'])} | {fmt(d['mAP75'])} | {fmt(d['mAP50_95'])} |")
    if YOLO.exists():
        y = json.loads(YOLO.read_text(encoding="utf-8"))["results_dict"]
        lines.append(f"| YOLOv11-OBB 参考（letterbox） | {fmt(y.get('metrics/mAP50(B)'))} | n/a | {fmt(y.get('metrics/mAP50-95(B)'))} |")

    d1, d1x = views["D1_net"], views["D1_exact"]
    a, b, c = views["D2a_current"], views["D2b_candidate"], views["D2c_properfit"]
    lines += ["", "## 2. 关键差值", "",
              f"- GT 重拟合缺陷对网络空间评测的影响（D1−D1x）：mAP50 {fmt(d1['mAP50']-d1x['mAP50'])}，"
              f"mAP75 {fmt(d1['mAP75']-d1x['mAP75'])}，mAP50-95 {fmt(d1['mAP50_95']-d1x['mAP50_95'])}",
              f"- 当前映射相对正确逆映射的损失（D2c−D2a）：mAP50 {fmt(c['mAP50']-a['mAP50'])}，"
              f"mAP75 {fmt(c['mAP75']-a['mAP75'])}，mAP50-95 {fmt(c['mAP50_95']-a['mAP50_95'])}",
              f"- 仓库重拟合 vs 正规拟合（D2c−D2b）：mAP50 {fmt(c['mAP50']-b['mAP50'])}，"
              f"mAP75 {fmt(c['mAP75']-b['mAP75'])}，mAP50-95 {fmt(c['mAP50_95']-b['mAP50_95'])}", ""]

    lines += ["## 3. 逐类 AP50", "",
              f"| 类别 | GT数 | " + " | ".join(order) + " |",
              "|---|---:|" + "---:|" * len(order)]
    for cl in classes:
        row = [f"| {cl} | {views['D1_net']['per_class'][cl]['n_gt']} "]
        for v in order:
            row.append(f"| {fmt(views[v]['per_class'].get(cl, {}).get('ap50'))} ")
        lines.append("".join(row) + "|")
    lines += ["", "## 4. 逐类 AP50-95", "",
              f"| 类别 | " + " | ".join(order) + " |",
              "|---|" + "---:|" * len(order)]
    for cl in classes:
        row = [f"| {cl} "]
        for v in order:
            row.append(f"| {fmt(views[v]['per_class'].get(cl, {}).get('ap50_95'))} ")
        lines.append("".join(row) + "|")

    lines += ["", "## 5. 操作点 P/R（score≥0.25, IoU50, 原图空间）", "",
              "| 类别 | D2a P | D2a R | D2c P | D2c R |", "|---|---:|---:|---:|---:|"]
    for cl in classes:
        pa = views["D2a_current"]["per_class"].get(cl, {}).get("pr_at_0.25", {})
        pc = views["D2c_properfit"]["per_class"].get(cl, {}).get("pr_at_0.25", {})
        lines.append(f"| {cl} | {fmt(pa.get('precision'),3)} | {fmt(pa.get('recall'),3)} | "
                     f"{fmt(pc.get('precision'),3)} | {fmt(pc.get('recall'),3)} |")

    lines += ["", "## 6. 匹配框几何误差（IoU≥0.5 匹配，原图空间）", "",
              "| 类别 | D2a 角度中位 | D2c 角度中位 | D2a 中心(归一) | D2c 中心(归一) |",
              "|---|---:|---:|---:|---:|"]
    for cl in classes:
        ga = views["D2a_current"]["per_class"].get(cl, {}).get("geometry", {})
        gc = views["D2c_properfit"]["per_class"].get(cl, {}).get("geometry", {})
        lines.append(f"| {cl} | {fmt(ga.get('angle_err_deg', {}).get('median'),2)} | "
                     f"{fmt(gc.get('angle_err_deg', {}).get('median'),2)} | "
                     f"{fmt(ga.get('center_err_norm', {}).get('median'),4)} | "
                     f"{fmt(gc.get('center_err_norm', {}).get('median'),4)} |")

    lines += ["", "## 7. 读法", "",
              "- D1 与 D1x 都在网络空间，仅 GT 定义不同；差值反映训练 GT 重拟合缺陷对评测的影响。",
              "- D2a 是生产现状；D2c 是较严谨的源空间逆映射；D2c−D2a 是仅修推理几何的潜在收益。",
              "- D2b 使用仓库 `xyxyxyxy_to_xywhr` 重拟合，强剪切时会失稳，故只作对照。",
              "- 若 D1x 明显低于 D1，说明模型学习/评测都在对齐被变形过的 GT，源空间真实精度会被高估。", ""]
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print("written", OUT)


if __name__ == "__main__":
    main()
