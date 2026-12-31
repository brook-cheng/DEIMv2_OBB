#!/usr/bin/env python3
"""Analyze the small_cls6 dataset by class from labelTxt files only.

Outputs JSON/CSV/Markdown tables and PNG figures under
docs/engineering/assets/20261231_1330_small_cls6_dataset/.

The geometry convention follows the six-bin evaluation pipeline:
short side = min(|p1-p0|, |p3-p0|) on the raw DOTA polygon.
Training counts include all labels (difficult included, matching the loader);
validation six-bin/funnel counts use non-difficult labels.
"""
from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

REPO = Path(__file__).resolve().parents[4]
OUT = REPO / "docs/engineering/assets/20261231_1330_small_cls6_dataset"
OUT.mkdir(parents=True, exist_ok=True)

HANDOFF = Path("/mnt/d/cx/thired/small_cls6_handoff")
QSUP = REPO / "out/dota_study/q_supplement"

CLASS_ORDER = [
    "small-vehicle",
    "ship",
    "large-vehicle",
    "bridge",
    "helicopter",
    "container-crane",
]
BIN_LABELS = ["<8", "[8,12)", "[12,16)", "[16,24)", "[24,32)", ">=32"]
BIN_EDGES = [8.0, 12.0, 16.0, 24.0, 32.0]
SPLITS = ["train_1024", "val_1024"]
COLORS = {
    "small-vehicle": "#1f77b4",
    "ship": "#2ca02c",
    "large-vehicle": "#17becf",
    "bridge": "#ff7f0e",
    "helicopter": "#d62728",
    "container-crane": "#9467bd",
}
BIN_COLORS = ["#1f77b4", "#2ca02c", "#17becf", "#ff7f0e", "#d62728", "#9467bd"]


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(REPO))
    except ValueError:
        return str(path)


def read_classes() -> list[str]:
    p = REPO / "configs/custom_obb/dota15/classes.txt"
    return [x.strip() for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def parse_label_file(path: Path):
    items = []
    malformed = blank = 0
    for ln in path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            blank += 1
            continue
        t = ln.split()
        if len(t) < 9:
            malformed += 1
            continue
        try:
            vals = [float(x) for x in t[:8]]
            difficult = int(t[9]) if len(t) > 9 else 0
        except ValueError:
            malformed += 1
            continue
        corners = np.asarray(vals, dtype=np.float64).reshape(4, 2)
        e0 = float(np.linalg.norm(corners[1] - corners[0]))
        e3 = float(np.linalg.norm(corners[3] - corners[0]))
        short = min(e0, e3)
        long_ = max(e0, e3)
        x = corners[:, 0]
        y = corners[:, 1]
        area = float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) * 0.5)
        items.append(
            {
                "cls": t[8],
                "difficult": difficult,
                "short": short,
                "long": long_,
                "area": area,
                "aspect": long_ / (short + 1e-9),
                "zero_short": short <= 1e-9,
            }
        )
    return items, malformed, blank


def desc(a: np.ndarray) -> dict:
    if len(a) == 0:
        return {"n": 0, "mean": None, "min": None, "p10": None, "p25": None,
                "median": None, "p75": None, "p90": None, "p95": None, "max": None}
    a = np.asarray(a, dtype=np.float64)
    return {
        "n": int(len(a)),
        "mean": float(a.mean()),
        "min": float(a.min()),
        "p10": float(np.percentile(a, 10)),
        "p25": float(np.percentile(a, 25)),
        "median": float(np.percentile(a, 50)),
        "p75": float(np.percentile(a, 75)),
        "p90": float(np.percentile(a, 90)),
        "p95": float(np.percentile(a, 95)),
        "max": float(a.max()),
    }


def count_desc(v: np.ndarray) -> dict:
    if len(v) == 0:
        return {"mean": None, "median": None, "p95": None, "max": None}
    return {
        "mean": float(v.mean()),
        "median": float(np.percentile(v, 50)),
        "p95": float(np.percentile(v, 95)),
        "max": int(v.max()),
    }


def bin_counts(a: np.ndarray) -> dict:
    if len(a) == 0:
        return {b: 0 for b in BIN_LABELS}
    idx = np.digitize(a, BIN_EDGES, right=False)
    return {b: int((idx == i).sum()) for i, b in enumerate(BIN_LABELS)}


def bin_shares(counts: dict, n: int) -> dict:
    if n == 0:
        return {b: 0.0 for b in BIN_LABELS}
    return {b: counts[b] / n for b in BIN_LABELS}


def summarize_variant(items: list[dict], n_patches: int, n_sources_split: int,
                      patch_counts: np.ndarray) -> dict:
    n = len(items)
    short = np.asarray([x["short"] for x in items], dtype=np.float64)
    long_ = np.asarray([x["long"] for x in items], dtype=np.float64)
    area = np.asarray([x["area"] for x in items], dtype=np.float64)
    aspect = np.asarray([x["aspect"] for x in items], dtype=np.float64)
    bc = bin_counts(short)
    bs = bin_shares(bc, n)
    present = patch_counts[patch_counts > 0]
    return {
        "n_boxes": int(n),
        "short_px": desc(short),
        "long_px": desc(long_),
        "area_px": desc(area),
        "aspect": desc(aspect),
        "bin_counts": bc,
        "bin_shares": bs,
        "share_lt8": float(bs["<8"]),
        "share_lt12": float(sum(bs[b] for b in BIN_LABELS[:2])),
        "share_lt16": float(sum(bs[b] for b in BIN_LABELS[:3])),
        "share_lt24": float(sum(bs[b] for b in BIN_LABELS[:4])),
        "share_lt32": float(sum(bs[b] for b in BIN_LABELS[:5])),
        "share_ge32": float(bs[">=32"]),
        "n_patches_present": int((patch_counts > 0).sum()),
        "patch_coverage": float((patch_counts > 0).sum() / n_patches),
        "per_patch_present_mean": float(present.mean()) if len(present) else None,
        "per_patch_present_median": float(np.median(present)) if len(present) else None,
        "per_patch_present_p95": float(np.percentile(present, 95)) if len(present) else None,
        "per_patch_present_max": int(present.max()) if len(present) else 0,
    }


def build_split(split: str, rows: list[dict], meta_split: dict):
    label_dir = HANDOFF / "labels" / split / "labelTxt"
    files = sorted(label_dir.glob("*.txt"))
    by_stem = {p.stem: p for p in files}
    csv_stems = {r["patch_stem"] for r in rows}
    source_by_stem = {r["patch_stem"]: r["source_image"] for r in rows}
    missing_labels = sorted(csv_stems - set(by_stem))
    extra_labels = sorted(set(by_stem) - csv_stems)
    n_sources = len(set(source_by_stem.values()))
    n_patches = len(files)

    patch_counts_all = {c: np.zeros(n_patches, dtype=np.int32) for c in CLASS_ORDER}
    patch_counts_nd = {c: np.zeros(n_patches, dtype=np.int32) for c in CLASS_ORDER}
    geom_all = {c: {"short": [], "long": [], "area": [], "aspect": []} for c in CLASS_ORDER}
    geom_nd = {c: {"short": [], "long": [], "area": [], "aspect": []} for c in CLASS_ORDER}
    src_all = {c: Counter() for c in CLASS_ORDER}
    src_nd = {c: Counter() for c in CLASS_ORDER}
    all_short, nd_short = [], []
    malformed = blank = unknown = zero_short = zero_short_nd = 0
    class_bad = Counter()
    diff_values = Counter()
    n_diff = n_nd = 0
    n_classes_all = np.zeros(n_patches, dtype=np.int8)
    n_classes_nd = np.zeros(n_patches, dtype=np.int8)
    total_boxes_per_patch_all = np.zeros(n_patches, dtype=np.int32)
    total_boxes_per_patch_nd = np.zeros(n_patches, dtype=np.int32)

    for i, p in enumerate(files):
        items, bad, blk = parse_label_file(p)
        malformed += bad
        blank += blk
        src = source_by_stem.get(p.stem, "UNMAPPED")
        classes_all_seen = set()
        classes_nd_seen = set()
        for it in items:
            diff_values[str(it["difficult"])] += 1
            c = it["cls"]
            if c not in CLASS_ORDER:
                unknown += 1
                class_bad[c] += 1
                continue
            if it["zero_short"]:
                zero_short += 1
                if it["difficult"] == 0:
                    zero_short_nd += 1
            patch_counts_all[c][i] += 1
            classes_all_seen.add(c)
            geom_all[c]["short"].append(it["short"])
            geom_all[c]["long"].append(it["long"])
            geom_all[c]["area"].append(it["area"])
            geom_all[c]["aspect"].append(it["aspect"])
            src_all[c][src] += 1
            all_short.append(it["short"])
            total_boxes_per_patch_all[i] += 1
            if it["difficult"] != 0:
                n_diff += 1
            else:
                n_nd += 1
                patch_counts_nd[c][i] += 1
                classes_nd_seen.add(c)
                geom_nd[c]["short"].append(it["short"])
                geom_nd[c]["long"].append(it["long"])
                geom_nd[c]["area"].append(it["area"])
                geom_nd[c]["aspect"].append(it["aspect"])
                src_nd[c][src] += 1
                nd_short.append(it["short"])
                total_boxes_per_patch_nd[i] += 1
        n_classes_all[i] = len(classes_all_seen)
        n_classes_nd[i] = len(classes_nd_seen)

    classes = {}
    total_all = int(sum(len(geom_all[c]["short"]) for c in CLASS_ORDER))
    total_nd = int(sum(len(geom_nd[c]["short"]) for c in CLASS_ORDER))

    def variant_summary(c: str, variant: str) -> dict:
        if variant == "all":
            pc = patch_counts_all[c]
            g = geom_all[c]
            sc = src_all[c]
            tot = total_all
        else:
            pc = patch_counts_nd[c]
            g = geom_nd[c]
            sc = src_nd[c]
            tot = total_nd
        items = [
            {"short": g["short"][i], "long": g["long"][i],
             "area": g["area"][i], "aspect": g["aspect"][i]}
            for i in range(len(g["short"]))
        ]
        out = summarize_variant(items, n_patches, n_sources, pc)
        out["box_share"] = float(out["n_boxes"] / tot) if tot else 0.0
        out["n_sources_present"] = int(len(sc))
        out["source_coverage"] = float(len(sc) / n_sources) if n_sources else 0.0
        counts = sorted(sc.values(), reverse=True)
        for k in (1, 5, 10):
            out[f"source_top{k}_share"] = (
                float(sum(counts[:k]) / out["n_boxes"]) if out["n_boxes"] else 0.0
            )
        return out

    for c in CLASS_ORDER:
        classes[c] = {
            "all": variant_summary(c, "all"),
            "nondiff": variant_summary(c, "nondiff"),
            "n_difficult": int(len(geom_all[c]["short"]) - len(geom_nd[c]["short"])),
            "difficult_fraction": (
                float(1.0 - len(geom_nd[c]["short"]) / len(geom_all[c]["short"]))
                if len(geom_all[c]["short"]) else 0.0
            ),
        }

    all_arr = np.asarray(all_short, dtype=np.float64)
    nd_arr = np.asarray(nd_short, dtype=np.float64)
    bc_all = bin_counts(all_arr)
    bc_nd = bin_counts(nd_arr)
    composition = {}
    for variant, bc in (("all", bc_all), ("nondiff", bc_nd)):
        comp = {}
        for b in BIN_LABELS:
            tot = sum(classes[c][variant]["bin_counts"][b] for c in CLASS_ORDER)
            comp[b] = {
                "n_boxes": int(tot),
                "by_class": {
                    c: {
                        "n": int(classes[c][variant]["bin_counts"][b]),
                        "share": (
                            float(classes[c][variant]["bin_counts"][b] / tot) if tot else 0.0
                        ),
                    }
                    for c in CLASS_ORDER
                },
            }
        composition[variant] = comp

    totals = {
        "n_patches": int(n_patches),
        "n_sources": int(n_sources),
        "n_boxes_all": int(total_all),
        "n_boxes_nondiff": int(total_nd),
        "n_difficult": int(n_diff),
        "difficult_fraction": float(n_diff / total_all) if total_all else 0.0,
        "short_px_all": desc(all_arr),
        "short_px_nondiff": desc(nd_arr),
        "bin_counts_all": bc_all,
        "bin_shares_all": bin_shares(bc_all, total_all),
        "bin_counts_nondiff": bc_nd,
        "bin_shares_nondiff": bin_shares(bc_nd, total_nd),
        "boxes_per_patch_all": count_desc(total_boxes_per_patch_all),
        "boxes_per_patch_nondiff": count_desc(total_boxes_per_patch_nd),
        "n_classes_per_patch_all": {
            "hist": {str(k): int((n_classes_all == k).sum()) for k in range(0, 7)},
            "multi_class_fraction": float((n_classes_all >= 2).sum() / n_patches),
            "mean": float(n_classes_all.mean()),
        },
        "n_classes_per_patch_nondiff": {
            "hist": {str(k): int((n_classes_nd == k).sum()) for k in range(0, 7)},
            "multi_class_fraction": float((n_classes_nd >= 2).sum() / n_patches),
            "mean": float(n_classes_nd.mean()),
        },
        "bin_class_composition": composition,
    }
    audit = {
        "n_label_files": int(n_patches),
        "n_csv_rows": int(len(rows)),
        "n_csv_stems": int(len(csv_stems)),
        "missing_labels": missing_labels,
        "extra_labels": extra_labels,
        "malformed_lines": int(malformed),
        "blank_lines": int(blank),
        "unknown_class_lines": int(unknown),
        "unknown_class_counts": dict(class_bad),
        "zero_short_boxes": int(zero_short),
        "zero_short_boxes_nondiff": int(zero_short_nd),
        "difficult_value_counts": {str(k): int(v) for k, v in sorted(diff_values.items())},
        "meta_expected": meta_split,
    }
    return {"totals": totals, "classes": classes}, audit


def load_ap(path: Path):
    j = json.loads(path.read_text(encoding="utf-8"))
    return {
        "overall_AP50": float(j["overall"]["AP50"]),
        "overall_AP75": float(j["overall"]["AP75"]),
        "overall_mAP50_95": float(j["overall"]["mAP50_95"]),
        "per_class_AP50": {c: float(j["overall"]["per_class"][c]["AP50"]) for c in CLASS_ORDER},
    }


def pct(x, nd=2):
    if x is None:
        return "—"
    return f"{100.0 * x:.{nd}f}%"


def num(x, nd=0):
    if x is None:
        return "—"
    if nd == 0:
        return f"{x:,.0f}"
    return f"{x:,.{nd}f}"


def write_tables(data, ap):
    lines = []
    lines.append("# small_cls6 数据集类别结构统计表（自动生成）")
    lines.append("")
    lines.append(f"- 生成时间：{data['meta']['generated_at']}")
    lines.append("- 标签目录：`/mnt/d/cx/thired/small_cls6_handoff/labels/<split>/labelTxt`")
    lines.append("- 短边定义：`min(|p1-p0|, |p3-p0|)`（原始 DOTA 标签多边形；与六档评测算子一致）")
    lines.append("- 训练统计包含全部标注（difficult 不筛除，与训练 loader 一致）；验证同时给出原始全部标注与非 difficult 标注。")
    lines.append("")
    lines.append("## 表 A 数据集规模与短边分档总量")
    lines.append("")
    lines.append("| 划分 | patch 数 | 源图数 | 原始 GT | 非 difficult | difficult 占比 | <8 | [8,12) | [12,16) | [16,24) | [24,32) | >=32 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for sp in SPLITS:
        t = data["splits"][sp]["totals"]
        bc = t["bin_counts_all"]
        lines.append(
            f"| {sp} | {t['n_patches']:,} | {t['n_sources']:,} | {t['n_boxes_all']:,} | "
            f"{t['n_boxes_nondiff']:,} | {pct(t['difficult_fraction'])} | "
            + " | ".join(f"{bc[b]:,}" for b in BIN_LABELS) + " |"
        )
    lines.append("")
    lines.append("## 表 B 各类别的样本支撑（train 全部标注 / val 非 difficult）")
    lines.append("")
    lines.append("| 类别 | train GT | train 占比 | train 含该类 patch% | train 含该类源图% | val 非 difficult GT | val 占比 | val 含该类 patch% | val 含该类源图% | val 含该类 patch 数 | val 源图数 | val Top10 源图集中度 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for c in CLASS_ORDER:
        tr = data["splits"]["train_1024"]["classes"][c]["all"]
        va = data["splits"]["val_1024"]["classes"][c]["nondiff"]
        lines.append(
            f"| {c} | {tr['n_boxes']:,} | {pct(tr['box_share'])} | {pct(tr['patch_coverage'])} | "
            f"{pct(tr['source_coverage'])} | {va['n_boxes']:,} | {pct(va['box_share'])} | "
            f"{pct(va['patch_coverage'])} | {pct(va['source_coverage'])} | "
            f"{va['n_patches_present']:,} | {va['n_sources_present']:,} | {pct(va['source_top10_share'])} |"
        )
    lines.append("")
    lines.append("## 表 C 各类别 short-side 六档分布（train 全部标注）")
    lines.append("")
    lines.append("| 类别 | GT | <8 | [8,12) | [12,16) | [16,24) | [24,32) | >=32 | <16 累计 | <32 累计 | short 中位 px | short P95 px | long 中位 px |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for c in CLASS_ORDER:
        v = data["splits"]["train_1024"]["classes"][c]["all"]
        s = v["bin_shares"]
        lines.append(
            f"| {c} | {v['n_boxes']:,} | " + " | ".join(pct(s[b], 1) for b in BIN_LABELS) +
            f" | {pct(v['share_lt16'], 1)} | {pct(v['share_lt32'], 1)} | "
            f"{num(v['short_px']['median'], 2)} | {num(v['short_px']['p95'], 2)} | "
            f"{num(v['long_px']['median'], 2)} |"
        )
    lines.append("")
    lines.append("## 表 D 各类别 short-side 六档分布（val 非 difficult）")
    lines.append("")
    lines.append("| 类别 | GT | <8 | [8,12) | [12,16) | [16,24) | [24,32) | >=32 | <16 累计 | <32 累计 | short 中位 px | short P95 px | long 中位 px |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for c in CLASS_ORDER:
        v = data["splits"]["val_1024"]["classes"][c]["nondiff"]
        s = v["bin_shares"]
        lines.append(
            f"| {c} | {v['n_boxes']:,} | " + " | ".join(pct(s[b], 1) for b in BIN_LABELS) +
            f" | {pct(v['share_lt16'], 1)} | {pct(v['share_lt32'], 1)} | "
            f"{num(v['short_px']['median'], 2)} | {num(v['short_px']['p95'], 2)} | "
            f"{num(v['long_px']['median'], 2)} |"
        )
    lines.append("")
    lines.append("## 表 E 验证集各尺寸档的类别构成（val 非 difficult；每格为 数量 / 占该档比例）")
    lines.append("")
    lines.append("| 类别 | " + " | ".join(BIN_LABELS) + " | 合计 |")
    lines.append("|---|" + "---:|" * 7)
    val = data["splits"]["val_1024"]
    for c in CLASS_ORDER:
        vals = []
        for b in BIN_LABELS:
            n = val["classes"][c]["nondiff"]["bin_counts"][b]
            tot = val["totals"]["bin_class_composition"]["nondiff"][b]["n_boxes"]
            vals.append(f"{n:,} / {pct(n / tot if tot else 0, 1)}")
        lines.append(f"| {c} | " + " | ".join(vals) + f" | {val['classes'][c]['nondiff']['n_boxes']:,} |")
    lines.append(
        "| 合计 | " + " | ".join(
            f"{val['totals']['bin_class_composition']['nondiff'][b]['n_boxes']:,} / 100%" for b in BIN_LABELS
        ) + f" | {val['totals']['n_boxes_nondiff']:,} |"
    )
    lines.append("")
    lines.append("## 表 F 各类别在 patch/源图中的实例数分布（val 非 difficult）")
    lines.append("")
    lines.append("| 类别 | GT | 含该类 patch 数 | 占全部 patch | 源图数 | 占全部源图 | Top1 源图占比 | Top5 源图占比 | Top10 源图占比 | 含该类 patch 内实例均值 | 中位 | P95 | 最大 | raw difficult 比例 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for c in CLASS_ORDER:
        v = val["classes"][c]["nondiff"]
        lines.append(
            f"| {c} | {v['n_boxes']:,} | {v['n_patches_present']:,} | {pct(v['patch_coverage'])} | "
            f"{v['n_sources_present']:,} | {pct(v['source_coverage'])} | "
            f"{pct(v['source_top1_share'])} | {pct(v['source_top5_share'])} | {pct(v['source_top10_share'])} | "
            f"{num(v['per_patch_present_mean'], 2)} | {num(v['per_patch_present_median'], 2)} | "
            f"{num(v['per_patch_present_p95'], 2)} | {v['per_patch_present_max']} | "
            f"{pct(val['classes'][c]['difficult_fraction'])} |"
        )
    lines.append("")
    lines.append("## 表 G train 与 val 的类别占比、尺寸差异")
    lines.append("")
    lines.append("| 类别 | train 占比 | val 原始占比 | val 非 difficult 占比 | 训练中位 short px | val 非 difficult 中位 short px | train <32 累计 | val 非 difficult <32 累计 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for c in CLASS_ORDER:
        tr = data["splits"]["train_1024"]["classes"][c]["all"]
        va = val["classes"][c]["nondiff"]
        var = val["classes"][c]["all"]
        lines.append(
            f"| {c} | {pct(tr['box_share'])} | {pct(var['box_share'])} | {pct(va['box_share'])} | "
            f"{num(tr['short_px']['median'], 2)} | {num(va['short_px']['median'], 2)} | "
            f"{pct(tr['share_lt32'])} | {pct(va['share_lt32'])} |"
        )
    lines.append("")
    lines.append("## 表 H 官方分类别 AP50（%；s_fz 与 YOLO11x-OBB 外部参照）")
    lines.append("")
    lines.append("| 模型 | " + " | ".join(["整体"] + CLASS_ORDER) + " |")
    lines.append("|---|" + "---:|" * 7)
    names = [
        ("s_fz last", ap["sfz_last"]),
        ("s_fz best_stg2", ap["sfz_best2"]),
        ("YOLO11x-OBB last（100ep 外部参照）", ap["yolo_last"]),
        ("YOLO11x-OBB best（100ep 外部参照）", ap["yolo_best"]),
    ]
    for label, a in names:
        lines.append(
            f"| {label} | {100*a['overall_AP50']:.2f} | " +
            " | ".join(f"{100*a['per_class_AP50'][c]:.2f}" for c in CLASS_ORDER) + " |"
        )
    lines.append("")
    lines.append("## 表 I 解析与一致性校验")
    lines.append("")
    lines.append("| 划分 | 检查项 | 实测 | 期望 | 通过 |")
    lines.append("|---|---|---:|---:|---|")
    for chk in data["meta"]["checks"]:
        lines.append(
            f"| {chk['split']} | {chk['name']} | {chk['actual']} | {chk['expected']} | "
            f"{'PASS' if chk['ok'] else 'FAIL'} |"
        )
    lines.append("")
    (OUT / "dataset_tables.md").write_text("\n".join(lines), encoding="utf-8")
    print("wrote", OUT / "dataset_tables.md")


def style_axis(ax):
    ax.grid(axis="x", alpha=0.25)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def make_figures(data, ap):
    plt.rcParams["font.sans-serif"] = ["WenQuanYi Zen Hei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    tr = data["splits"]["train_1024"]
    va = data["splits"]["val_1024"]
    n = len(CLASS_ORDER)
    y = np.arange(n)

    # Figure 1: support across train/val
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 5.0))
    tr_counts = [tr["classes"][c]["all"]["n_boxes"] for c in CLASS_ORDER]
    va_counts = [va["classes"][c]["nondiff"]["n_boxes"] for c in CLASS_ORDER]
    w = 0.38
    ax = axes[0]
    ax.barh(y + w / 2, tr_counts, height=w, color="#2B6CB0", label="train 全部标注")
    ax.barh(y - w / 2, va_counts, height=w, color="#D55E00", label="val 非 difficult")
    ax.set_xscale("log")
    ax.set_xlim(18, max(tr_counts + va_counts) * 4.0)
    ax.set_yticks(y)
    ax.set_yticklabels(CLASS_ORDER, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("GT 实例数（对数坐标）")
    ax.set_title("(a) 各类别实例数")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.grid(axis="x", which="both", alpha=0.25)
    ax.set_axisbelow(True)
    for i, (a, b) in enumerate(zip(tr_counts, va_counts)):
        ax.text(a * 1.12, i + w / 2, f"{a:,}", va="center", fontsize=7.2, color="#1B4F86")
        ax.text(b * 1.12, i - w / 2, f"{b:,}", va="center", fontsize=7.2, color="#A34400")
    for ax, vals_tr, vals_va, title in [
        (axes[1], [tr["classes"][c]["all"]["patch_coverage"] for c in CLASS_ORDER],
         [va["classes"][c]["nondiff"]["patch_coverage"] for c in CLASS_ORDER],
         "(b) 含该类别的 patch 占比"),
        (axes[2], [tr["classes"][c]["all"]["source_coverage"] for c in CLASS_ORDER],
         [va["classes"][c]["nondiff"]["source_coverage"] for c in CLASS_ORDER],
         "(c) 含该类别的源图占比"),
    ]:
        ax.barh(y + w / 2, [100 * v for v in vals_tr], height=w, color="#2B6CB0")
        ax.barh(y - w / 2, [100 * v for v in vals_va], height=w, color="#D55E00")
        ax.set_yticks(y)
        ax.set_yticklabels([""] * n)
        ax.invert_yaxis()
        ax.set_xlim(0, 100)
        ax.set_xlabel("占比 (%)")
        ax.set_title(title)
        style_axis(ax)
        for i, (a, b) in enumerate(zip(vals_tr, vals_va)):
            ax.text(100 * a + 0.8, i + w / 2, f"{100*a:.1f}", va="center", fontsize=6.8)
            ax.text(100 * b + 0.8, i - w / 2, f"{100*b:.1f}", va="center", fontsize=6.8)
    fig.suptitle("small_cls6 训练/验证集类别支撑（按类别由多到少排序）", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "fig01_class_support.png", dpi=180)
    plt.close(fig)

    # Figure 2: size composition train all / val non-difficult
    fig, axes = plt.subplots(1, 2, figsize=(14.6, 5.0), sharey=True)
    for ax, block, variant, title in [
        (axes[0], tr, "all", "(a) train 全部标注"),
        (axes[1], va, "nondiff", "(b) val 非 difficult"),
    ]:
        left = np.zeros(n)
        for j, b in enumerate(BIN_LABELS):
            vals = np.asarray([
                block["classes"][c][variant]["bin_shares"][b] * 100 for c in CLASS_ORDER
            ])
            ax.barh(y, vals, left=left, height=0.62, color=BIN_COLORS[j], label=b)
            left += vals
        ax.set_yticks(y)
        ax.set_yticklabels(CLASS_ORDER, fontsize=9)
        ax.invert_yaxis()
        ax.set_xlim(0, 100)
        ax.set_xlabel("短边分档占比 (%)")
        ax.set_title(title)
        ax.grid(axis="x", alpha=0.25)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("各类别的短边六档构成（短边 = min(|p1-p0|, |p3-p0|)）", fontsize=12)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(OUT / "fig02_size_composition.png", dpi=180)
    plt.close(fig)

    # Figure 3: ECDF short side
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.0), sharey=True)
    for ax, block, variant, title in [
        (axes[0], tr, "all", "(a) train 全部标注"),
        (axes[1], va, "nondiff", "(b) val 非 difficult"),
    ]:
        for c in CLASS_ORDER:
            # ECDF recomputed from bin counts is not enough; use saved arrays via data path.
            pass
    # Recompute ECDF arrays directly from labels here (cheap, keeps JSON compact).
    ecdf = {}
    for sp in SPLITS:
        arrs = {c: [] for c in CLASS_ORDER}
        for p in sorted((HANDOFF / "labels" / sp / "labelTxt").glob("*.txt")):
            items, _, _ = parse_label_file(p)
            for it in items:
                if sp == "train_1024" or it["difficult"] == 0:
                    if it["cls"] in arrs:
                        arrs[it["cls"]].append(it["short"])
        ecdf[sp] = {c: np.sort(np.asarray(v, dtype=np.float64)) for c, v in arrs.items()}
    for ax, sp, title in [
        (axes[0], "train_1024", "(a) train 全部标注"),
        (axes[1], "val_1024", "(b) val 非 difficult"),
    ]:
        for c in CLASS_ORDER:
            a = ecdf[sp][c]
            if len(a) == 0:
                continue
            yy = np.arange(1, len(a) + 1) / len(a)
            ax.plot(a, yy, color=COLORS[c], lw=1.6, label=c)
        for edge in BIN_EDGES:
            ax.axvline(edge, color="#888888", ls="--", lw=0.8, alpha=0.75)
        ax.set_xscale("log")
        ax.set_xlim(3, max(64, max(float(a.max()) for a in ecdf[sp].values()) * 1.15))
        ax.set_xticks([4, 8, 12, 16, 24, 32, 64, 128, 256])
        ax.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
        ax.set_yticks(np.arange(0, 1.01, 0.1))
        ax.set_ylim(0, 1.01)
        ax.set_xlabel("短边长度 (px，对数坐标；虚线 8/12/16/24/32)")
        ax.set_ylabel("累计比例")
        ax.set_title(title)
        ax.grid(alpha=0.22)
        ax.set_axisbelow(True)
    handles = [plt.Line2D([0], [0], color=COLORS[c], lw=2, label=c) for c in CLASS_ORDER]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("各类别短边长度的经验累计分布（ECDF）", fontsize=12)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.savefig(OUT / "fig03_short_side_ecdf.png", dpi=180)
    plt.close(fig)

    # Figure 4: val bin composition by class
    fig, ax = plt.subplots(figsize=(11.5, 5.0))
    xb = np.arange(len(BIN_LABELS))
    bottom = np.zeros(len(BIN_LABELS))
    for c in CLASS_ORDER:
        vals = np.asarray([
            va["totals"]["bin_class_composition"]["nondiff"][b]["by_class"][c]["share"] * 100
            for b in BIN_LABELS
        ])
        ax.bar(xb, vals, bottom=bottom, width=0.64, color=COLORS[c], label=c)
        bottom += vals
    ax.set_xticks(xb)
    ax.set_xticklabels([f"{b}\n(n={va['totals']['bin_class_composition']['nondiff'][b]['n_boxes']:,})" for b in BIN_LABELS])
    ax.set_ylim(0, 100)
    ax.set_ylabel("该尺寸档内 GT 的类别占比 (%)")
    ax.set_title("val 非 difficult 各短边档的类别构成")
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", ncol=6, frameon=False, bbox_to_anchor=(0.5, 1.12), fontsize=8.5)
    fig.tight_layout()
    fig.savefig(OUT / "fig04_val_bin_composition.png", dpi=180)
    plt.close(fig)

    # Figure 5: per-class AP50
    fig, ax = plt.subplots(figsize=(12.2, 4.8))
    w = 0.26
    vals_list = [
        ("s_fz last", [100 * ap["sfz_last"]["per_class_AP50"][c] for c in CLASS_ORDER], "#7F7F7F"),
        ("s_fz best_stg2", [100 * ap["sfz_best2"]["per_class_AP50"][c] for c in CLASS_ORDER], "#2B6CB0"),
        ("YOLO11x-OBB best（100ep 外部参照）", [100 * ap["yolo_best"]["per_class_AP50"][c] for c in CLASS_ORDER], "#D55E00"),
    ]
    for k, (lab, vals, col) in enumerate(vals_list):
        ax.bar(xb + (k - 1) * w, vals, width=w, color=col, label=lab)
        for i, v in enumerate(vals):
            ax.text(xb[i] + (k - 1) * w, v + 1.2, f"{v:.1f}", ha="center", fontsize=6.5, color=col)
    ax.set_xticks(xb)
    ax.set_xticklabels(CLASS_ORDER)
    ax.set_ylim(0, 100)
    ax.set_ylabel("AP50 (%)")
    ax.set_title("官方分类别 AP50：baseline s_fz 与 YOLO11x-OBB 外部参照")
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fig05_class_ap50.png", dpi=180)
    plt.close(fig)

    print("wrote 5 figures")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    classes_all = read_classes()
    six = sorted(CLASS_ORDER)
    meta = json.loads((HANDOFF / "labels/subset_meta.json").read_text(encoding="utf-8"))
    summary = json.loads((HANDOFF / "summary.json").read_text(encoding="utf-8"))
    rows_all = list(csv.DictReader((HANDOFF / "patch_index.csv").open(encoding="utf-8")))
    rows_by_split = {sp: [r for r in rows_all if r["split"] == sp] for sp in SPLITS}

    data = {
        "meta": {
            "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "handoff": str(HANDOFF),
            "class_order": CLASS_ORDER,
            "all_label_space": classes_all,
            "bin_edges_px": [0, 8, 12, 16, 24, 32, None],
            "short_side_definition": "min(|p1-p0|, |p3-p0|) on raw DOTA polygon",
            "subset_rule": meta["rule"],
            "subset_class_selection": meta["class_selection"],
            "note_train_counts": "all labels including difficult (training loader does not filter difficult)",
            "note_val_counts": "raw counts include difficult; primary size/funnel statistics use non-difficult labels",
            "checks": [],
        },
        "splits": {},
        "checks": [],
    }
    audits = {}
    for sp in SPLITS:
        entry, audit = build_split(sp, rows_by_split[sp], meta["splits"][sp])
        data["splits"][sp] = entry
        audits[sp] = audit
        # checks
        meta_sp = meta["splits"][sp]
        t = entry["totals"]
        checks = data["meta"]["checks"]
        checks.append({"split": sp, "name": "label files vs subset_meta n_images_kept",
                       "actual": t["n_patches"], "expected": meta_sp["n_images_kept"],
                       "ok": t["n_patches"] == meta_sp["n_images_kept"]})
        checks.append({"split": sp, "name": "CSV rows == label files",
                       "actual": len(rows_by_split[sp]), "expected": t["n_patches"],
                       "ok": len(rows_by_split[sp]) == t["n_patches"] and not audit["missing_labels"] and not audit["extra_labels"]})
        checks.append({"split": sp, "name": "source images vs summary.json",
                       "actual": t["n_sources"], "expected": summary[sp]["source_images"],
                       "ok": t["n_sources"] == summary[sp]["source_images"]})
        checks.append({"split": sp, "name": "raw GT total vs subset_meta n_boxes_kept",
                       "actual": t["n_boxes_all"], "expected": meta_sp["n_boxes_kept"],
                       "ok": t["n_boxes_all"] == meta_sp["n_boxes_kept"]})
        checks.append({"split": sp, "name": "malformed lines",
                       "actual": audit["malformed_lines"], "expected": 0, "ok": audit["malformed_lines"] == 0})
        checks.append({"split": sp, "name": "unknown class lines",
                       "actual": audit["unknown_class_lines"], "expected": 0, "ok": audit["unknown_class_lines"] == 0})
        checks.append({"split": sp, "name": "non-difficult zero-short-side boxes",
                       "actual": audit["zero_short_boxes_nondiff"], "expected": 0,
                       "ok": audit["zero_short_boxes_nondiff"] == 0})
        for c in CLASS_ORDER:
            actual = entry["classes"][c]["all"]["n_boxes"]
            expected = meta_sp["class_counts_kept"][c]
            checks.append({"split": sp, "name": f"raw GT {c}", "actual": actual,
                           "expected": expected, "ok": actual == expected})
        checks.append({"split": sp, "name": "sum of six bins == raw GT total",
                       "actual": sum(t["bin_counts_all"].values()), "expected": t["n_boxes_all"],
                       "ok": sum(t["bin_counts_all"].values()) == t["n_boxes_all"]})
        checks.append({"split": sp, "name": "sum of class counts == raw GT total",
                       "actual": sum(entry["classes"][c]["all"]["n_boxes"] for c in CLASS_ORDER),
                       "expected": t["n_boxes_all"],
                       "ok": sum(entry["classes"][c]["all"]["n_boxes"] for c in CLASS_ORDER) == t["n_boxes_all"]})
    train_sources = {r["source_image"] for r in rows_by_split["train_1024"]}
    val_sources = {r["source_image"] for r in rows_by_split["val_1024"]}
    overlap_sources = train_sources & val_sources
    data["meta"]["checks"].append({
        "split": "train_vs_val", "name": "source_image overlap",
        "actual": len(overlap_sources), "expected": 0, "ok": len(overlap_sources) == 0,
    })
    data["meta"]["source_image_overlap"] = sorted(overlap_sources)
    # Expected non-difficult val totals from the previously verified six-bin evaluation.
    va = data["splits"]["val_1024"]["totals"]
    data["meta"]["checks"].append({
        "split": "val_1024", "name": "non-difficult GT total", "actual": va["n_boxes_nondiff"],
        "expected": 49376, "ok": va["n_boxes_nondiff"] == 49376,
    })
    expected_val_bins = {"<8": 2927, "[8,12)": 13297, "[12,16)": 13243,
                         "[16,24)": 14310, "[24,32)": 4355, ">=32": 1244}
    for b, exp in expected_val_bins.items():
        act = va["bin_counts_nondiff"][b]
        data["meta"]["checks"].append({
            "split": "val_1024", "name": f"non-difficult bin {b}",
            "actual": act, "expected": exp, "ok": act == exp,
        })
    data["meta"]["audits"] = audits
    data["meta"]["all_checks_ok"] = all(c["ok"] for c in data["meta"]["checks"])
    if not data["meta"]["all_checks_ok"]:
        failed = [c for c in data["meta"]["checks"] if not c["ok"]]
        raise RuntimeError(f"validation failed: {failed}")

    ap = {
        "sfz_last": load_ap(QSUP / "ap_ap_cls6_90ep_sfz_last_sixbins.json"),
        "sfz_best2": load_ap(QSUP / "ap_ap_cls6_90ep_sfz_best2_sixbins.json"),
        "yolo_last": load_ap(QSUP / "ap_ap_cls6_90ep_yolo11x_obb_last_sixbins.json"),
        "yolo_best": load_ap(QSUP / "ap_ap_cls6_90ep_yolo11x_obb_best_sixbins.json"),
    }
    data["ap_reference"] = ap
    (OUT / "dataset_stats.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("wrote", OUT / "dataset_stats.json")

    # CSV
    fields = ["split", "variant", "class", "n_boxes", "box_share", "n_patches_present",
              "patch_coverage", "n_sources_present", "source_coverage", "source_top1_share",
              "source_top5_share", "source_top10_share", "per_patch_present_mean",
              "per_patch_present_median", "per_patch_present_p95", "per_patch_present_max",
              "difficult_fraction"] + [f"bin_{b}" for b in BIN_LABELS] + [
              "share_lt8", "share_lt16", "share_lt32", "short_mean", "short_p25",
              "short_median", "short_p75", "short_p95", "long_median", "area_median",
              "area_p95", "aspect_median"]
    with (OUT / "dataset_class_stats.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for sp in SPLITS:
            for variant in ("all", "nondiff"):
                for c in CLASS_ORDER:
                    v = data["splits"][sp]["classes"][c][variant]
                    row = {
                        "split": sp, "variant": variant, "class": c,
                        "n_boxes": v["n_boxes"], "box_share": v["box_share"],
                        "n_patches_present": v["n_patches_present"],
                        "patch_coverage": v["patch_coverage"],
                        "n_sources_present": v["n_sources_present"],
                        "source_coverage": v["source_coverage"],
                        "source_top1_share": v["source_top1_share"],
                        "source_top5_share": v["source_top5_share"],
                        "source_top10_share": v["source_top10_share"],
                        "per_patch_present_mean": v["per_patch_present_mean"],
                        "per_patch_present_median": v["per_patch_present_median"],
                        "per_patch_present_p95": v["per_patch_present_p95"],
                        "per_patch_present_max": v["per_patch_present_max"],
                        "difficult_fraction": data["splits"][sp]["classes"][c]["difficult_fraction"],
                        "share_lt8": v["share_lt8"], "share_lt16": v["share_lt16"],
                        "share_lt32": v["share_lt32"],
                        "short_mean": v["short_px"]["mean"], "short_p25": v["short_px"]["p25"],
                        "short_median": v["short_px"]["median"], "short_p75": v["short_px"]["p75"],
                        "short_p95": v["short_px"]["p95"], "long_median": v["long_px"]["median"],
                        "area_median": v["area_px"]["median"], "area_p95": v["area_px"]["p95"],
                        "aspect_median": v["aspect"]["median"],
                    }
                    for b in BIN_LABELS:
                        row[f"bin_{b}"] = v["bin_counts"][b]
                    w.writerow(row)
    print("wrote", OUT / "dataset_class_stats.csv")

    write_tables(data, ap)
    make_figures(data, ap)
    print("ALL_DATASET_STATS_DONE checks=", len(data["meta"]["checks"]))


if __name__ == "__main__":
    main()
