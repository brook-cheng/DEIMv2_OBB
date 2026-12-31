#!/usr/bin/env python3
"""Extract official per-class metrics for small-vehicle and ship.

Reads only the 14 official six-bin AP JSON files and the dataset statistics;
no model inference, no checkpoint change.
"""
from __future__ import annotations

import json
from pathlib import Path

REPO = Path("/mnt/d/cx/thired/deimv2_daod")
Q = REPO / "out/dota_study/q_supplement"
OUT = REPO / "docs/engineering/assets/20261231_1400_two_class_metrics"
OUT.mkdir(parents=True, exist_ok=True)

CLASSES = ["small-vehicle", "ship"]
BINS = ["<8", "[8,12)", "[12,16)", "[16,24)", "[24,32)", ">=32"]
MODELS = [
    ("sfz", "baseline s_fz", "baseline"),
    ("d1_sch1", "d1_sch1 LtR", "scheme"),
    ("d1_sch2", "d1_sch2 LtD", "scheme"),
    ("d2_tinyformer", "d2_tinyformer PBM", "scheme"),
    ("d3_qrefiner", "d3_qrefiner QCR", "scheme"),
    ("d5_dpgs", "d5_dpgs DPGS", "scheme"),
    ("yolo11x_obb", "YOLO11x-OBB (100ep)", "reference"),
]


def pct(x):
    return f"{100.0 * x:.2f}" if isinstance(x, (int, float)) else "—"


def pp(x):
    return f"{100.0 * x:+.2f}" if isinstance(x, (int, float)) else "—"


def two_class(pc):
    out = {}
    for k_src, k_dst in (("AP50", "AP50"), ("AP75", "AP75"), ("AP50_95", "mAP50_95"),
                         ("precision", "precision"), ("recall", "recall"), ("f1", "f1")):
        out[k_dst] = sum(pc[c][k_src] for c in CLASSES) / len(CLASSES)
    return out


def load():
    data = {"scope": "official six-bin AP JSON; per-class metrics and by_size.per_class_mAP50",
            "source_dir": str(Q.relative_to(REPO)),
            "classes": CLASSES, "models": {}}
    for model, display, role in MODELS:
        tags = [("last", "last"), ("best", "best")] if model == "yolo11x_obb" else [("last", "last"), ("best2", "best2")]
        data["models"][model] = {"display": display, "role": role, "ckpts": {}}
        for tag, file_tag in tags:
            p = Q / f"ap_ap_cls6_90ep_{model}_{file_tag}_sixbins.json"
            j = json.loads(p.read_text())
            per_class = j["overall"]["per_class"]
            row = {
                "source_file": p.name,
                "overall": {k: j["overall"][k] for k in ("AP50", "AP75", "mAP50_95", "precision", "recall", "f1")},
                "classes": {c: {k: per_class[c][k] for k in ("AP50", "AP75", "AP50_95", "precision", "recall", "f1")} for c in CLASSES},
                "two_class_macro": two_class(per_class),
                "size_AP50": {c: {b: j["by_size"][b]["per_class_mAP50"].get(c) for b in BINS} for c in CLASSES},
                "size_bin_n_gt": {b: j["by_size"][b]["n_gt"] for b in BINS},
            }
            data["models"][model]["ckpts"][tag] = row
    stats = json.loads((REPO / "docs/engineering/assets/20261231_1330_small_cls6_dataset/dataset_stats.json").read_text())
    data["val_support_nondiff"] = {c: stats["splits"]["val_1024"]["classes"][c]["nondiff"]["bin_counts"] for c in CLASSES}
    return data


def write_assets(data):
    (OUT / "two_class_metrics.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    lines = ["# small-vehicle 与 ship 官方分类别指标（自动汇总）", ""]
    lines.append("来源：`out/dota_study/q_supplement/ap_ap_cls6_90ep_<model>_<ckpt>_sixbins.json` 的 "
                 "`overall.per_class` 与 `by_size[*].per_class_mAP50`；仅重排官方结果，不重新推理。"
                 "AP 数值单位为 %；two-class macro 为两类 AP 的算术平均（非按 GT 数加权）。")
    lines.append("")
    for c in CLASSES:
        lines.append(f"## {c} 分类别主指标（%）")
        lines.append("")
        lines.append("| 模型 | ckpt | AP50 | AP75 | mAP50-95 | Precision | Recall | F1 |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
        for model, meta in data["models"].items():
            for tag, r in meta["ckpts"].items():
                v = r["classes"][c]
                lines.append(f"| {meta['display']} | {tag} | {pct(v['AP50'])} | {pct(v['AP75'])} | "
                             f"{pct(v['AP50_95'])} | {pct(v['precision'])} | {pct(v['recall'])} | {pct(v['f1'])} |")
        lines.append("")
        lines.append(f"## {c} 分尺寸档 AP50（%）与验证集 non-difficult GT 支撑（n）")
        lines.append("")
        lines.append("| 模型 | ckpt | " + " | ".join(BINS) + " |")
        lines.append("|---|---|" + "---:|" * len(BINS))
        sup = data["val_support_nondiff"][c]
        lines.append("| **GT 数（non-difficult）** | — | " + " | ".join(str(sup[b]) for b in BINS) + " |")
        for model, meta in data["models"].items():
            for tag, r in meta["ckpts"].items():
                lines.append(f"| {meta['display']} | {tag} | " + " | ".join(pct(r["size_AP50"][c][b]) for b in BINS) + " |")
        lines.append("")
    lines.append("## 两类宏平均与相对 baseline 的差值")
    lines.append("")
    lines.append("| 模型 | ckpt | 对照 baseline | 两类 AP50 | 两类 AP75 | 两类 mAP50-95 | ΔAP50 pp | ΔAP75 pp | ΔmAP pp |")
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|")
    base = {tag: data["models"]["sfz"]["ckpts"][tag] for tag in ("last", "best2")}
    for model, meta in data["models"].items():
        for tag, r in meta["ckpts"].items():
            ref_tag = "best2" if tag == "best" else tag
            ref = base[ref_tag]["two_class_macro"]
            cur = r["two_class_macro"]
            ref_label = f"baseline {ref_tag}"
            lines.append(f"| {meta['display']} | {tag} | {ref_label} | {pct(cur['AP50'])} | {pct(cur['AP75'])} | "
                         f"{pct(cur['mAP50_95'])} | {pp(cur['AP50'] - ref['AP50'])} | "
                         f"{pp(cur['AP75'] - ref['AP75'])} | {pp(cur['mAP50_95'] - ref['mAP50_95'])} |")
    lines.append("")
    lines.append("## 分类别相对 baseline 差值（pp）")
    lines.append("")
    lines.append("| 模型 | ckpt | 对照 baseline | small ΔAP50 | small ΔAP75 | small ΔmAP | ship ΔAP50 | ship ΔAP75 | ship ΔmAP |")
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|")
    for model, meta in data["models"].items():
        for tag, r in meta["ckpts"].items():
            ref_tag = "best2" if tag == "best" else tag
            ref = base[ref_tag]
            lines.append(f"| {meta['display']} | {tag} | baseline {ref_tag} | "
                         f"{pp(r['classes']['small-vehicle']['AP50'] - ref['classes']['small-vehicle']['AP50'])} | "
                         f"{pp(r['classes']['small-vehicle']['AP75'] - ref['classes']['small-vehicle']['AP75'])} | "
                         f"{pp(r['classes']['small-vehicle']['AP50_95'] - ref['classes']['small-vehicle']['AP50_95'])} | "
                         f"{pp(r['classes']['ship']['AP50'] - ref['classes']['ship']['AP50'])} | "
                         f"{pp(r['classes']['ship']['AP75'] - ref['classes']['ship']['AP75'])} | "
                         f"{pp(r['classes']['ship']['AP50_95'] - ref['classes']['ship']['AP50_95'])} |")
    (OUT / "two_class_tables.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    data = load()
    write_assets(data)
    print("WROTE", OUT)
    # concise console table for verification
    for model, meta in data["models"].items():
        for tag, r in meta["ckpts"].items():
            s, h, m = r["classes"]["small-vehicle"], r["classes"]["ship"], r["two_class_macro"]
            print(f"{model:14s} {tag:5s} small {pct(s['AP50'])}/{pct(s['AP75'])}/{pct(s['AP50_95'])} "
                  f"ship {pct(h['AP50'])}/{pct(h['AP75'])}/{pct(h['AP50_95'])} "
                  f"macro {pct(m['AP50'])}/{pct(m['AP75'])}/{pct(m['mAP50_95'])}")
    for c in CLASSES:
        print("SIZE", c, data["val_support_nondiff"][c])


if __name__ == "__main__":
    main()
