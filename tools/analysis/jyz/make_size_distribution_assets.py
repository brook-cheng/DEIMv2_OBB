#!/usr/bin/env python3
"""Build figures, CSV and Markdown summary for the five-class target-size analysis."""
from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path("/mnt/d/cx/thired/deimv2_daod")
SRC = REPO / "out/dota_study/jyz_size_dist/size_distribution.json"
OUT = REPO / "docs/engineering/assets/20261231_jyz_5class_size_distribution"
OUT.mkdir(parents=True, exist_ok=True)

RES = ["640", "960", "1024", "1280"]
COLORS = {"640": "#1f77b4", "960": "#2ca02c", "1024": "#ff7f0e", "1280": "#d62728"}
GROUPS = ["all", "jyz_pin", "jyz_shackle", "drop_outfuse", "surgearreste_outfuse", "surgearreste"]
LABELS = {
    "all": "all classes",
    "jyz_pin": "jyz_pin",
    "jyz_shackle": "jyz_shackle",
    "drop_outfuse": "drop_outfuse",
    "surgearreste_outfuse": "surgearreste_outfuse",
    "surgearreste": "surgearreste",
}
CN = {
    "all": "全部类别",
    "jyz_pin": "jyz_pin",
    "jyz_shackle": "jyz_shackle",
    "drop_outfuse": "drop_outfuse",
    "surgearreste_outfuse": "surgearreste_outfuse",
    "surgearreste": "surgearreste",
}
BAND_NAMES = ["<8 px", "[8,16) px", "[16,32) px", ">=32 px"]
BAND_COLORS = ["#d62728", "#ff7f0e", "#2ca02c", "#1f77b4"]


def load():
    return json.loads(SRC.read_text(encoding="utf-8"))


def fmt_q(s):
    return f"{s['p50']:.2f} [{s['p25']:.2f}, {s['p75']:.2f}]"


def bands(entry):
    b = {x["bin"]: x["fraction"] for x in entry["short_bins"]}
    return [
        b["<8"],
        b["[8,12)"] + b["[12,16)"],
        b["[16,24)"] + b["[24,32)"],
        b["[32,64)"] + b["[64,128)"] + b["[128,256)"] + b[">=256"],
    ]


def save_fig(fig, name):
    p = OUT / name
    fig.savefig(p, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", p, flush=True)


def fig_cdf(d):
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.8))
    qy = np.arange(1, 100)
    for ax, grp in zip(axes.ravel(), GROUPS):
        for R in RES:
            x = np.asarray(d["splits"]["train"]["resolutions"][R][grp]["short_quantiles_q01_99"])
            ax.plot(x, qy, color=COLORS[R], lw=1.8, label=f"{R}px")
        for t in (8, 16, 32):
            ax.axvline(t, color="grey", ls=":", lw=0.9, alpha=0.8)
        ax.set_xscale("log")
        ax.set_xlim(3, 220)
        ax.set_xticks([4, 8, 16, 32, 64, 128])
        ax.set_xticklabels(["4", "8", "16", "32", "64", "128"])
        ax.set_ylim(0, 100)
        n = d["splits"]["train"]["resolutions"]["640"][grp]["n_boxes"]
        ax.set_title(f"{LABELS[grp]} (n={n:,})", fontsize=10)
        ax.grid(alpha=0.25, which="both")
        ax.set_xlabel("fitted OBB short edge in input pixels (log scale)", fontsize=8)
        ax.set_ylabel("cumulative share of boxes (%)", fontsize=8)
    axes[0, 0].legend(title="input resolution", fontsize=8, title_fontsize=8, loc="upper left", frameon=False)
    fig.suptitle("Five-class training target short-edge CDF at 640 / 960 / 1024 / 1280 (static OBBResize geometry)", y=1.00, fontsize=12)
    fig.tight_layout()
    save_fig(fig, "fig01_short_edge_cdf.png")


def fig_edges_iqr(d):
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), sharey=True)
    offsets = {"640": -0.27, "960": -0.09, "1024": 0.09, "1280": 0.27}
    for ax, key, title in (
        (axes[0], "short", "OBB short edge: median and interquartile range"),
        (axes[1], "long", "OBB long edge: median and interquartile range"),
    ):
        for gi, grp in enumerate(GROUPS):
            y0 = len(GROUPS) - 1 - gi
            for R in RES:
                s = d["splits"]["train"]["resolutions"][R][grp][key]
                y = y0 + offsets[R]
                ax.errorbar(s["p50"], y,
                            xerr=[[s["p50"] - s["p25"]], [s["p75"] - s["p50"]]],
                            fmt="o", markersize=4.2, capsize=2.2, lw=1.2,
                            color=COLORS[R], label=f"{R}px" if gi == 0 else None)
        ax.set_yticks(range(len(GROUPS)))
        ax.set_yticklabels(list(reversed([LABELS[g] for g in GROUPS])))
        ax.set_xlabel("input pixels")
        ax.set_title(title, fontsize=10, loc="left")
        ax.grid(alpha=0.25, axis="x")
        ax.set_xlim(left=0)
    axes[0].legend(title="input resolution", fontsize=8, title_fontsize=8, loc="lower right", frameon=False)
    fig.suptitle("Five-class training target size vs input resolution (median [P25, P75])", y=1.01, fontsize=12)
    fig.tight_layout()
    save_fig(fig, "fig02_obb_edge_iqr.png")


def fig_bands(d):
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.8), sharey=True)
    xs = np.arange(len(RES))
    for ax, grp in zip(axes.ravel(), GROUPS):
        bottom = np.zeros(len(RES))
        vals_by_band = {name: [] for name in BAND_NAMES}
        for R in RES:
            bs = bands(d["splits"]["train"]["resolutions"][R][grp])
            for name, v in zip(BAND_NAMES, bs):
                vals_by_band[name].append(100 * v)
        for name, color in zip(BAND_NAMES, BAND_COLORS):
            v = np.array(vals_by_band[name])
            ax.bar(xs, v, bottom=bottom, color=color, width=0.68, label=name)
            for i, (val, b) in enumerate(zip(v, bottom)):
                if val >= 8:
                    ax.text(xs[i], b + val / 2, f"{val:.1f}%", ha="center", va="center", fontsize=7,
                            color="white" if name == "<8 px" else "black")
            bottom += v
        n = d["splits"]["train"]["resolutions"]["640"][grp]["n_boxes"]
        ax.set_xticks(xs)
        ax.set_xticklabels(RES)
        ax.set_ylim(0, 100)
        ax.set_title(f"{LABELS[grp]} (n={n:,})", fontsize=10)
        ax.set_xlabel("input resolution (px)")
        ax.grid(alpha=0.2, axis="y")
    axes[0, 0].set_ylabel("share of boxes (%)")
    axes[1, 0].set_ylabel("share of boxes (%)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.985))
    fig.suptitle("Five-class training OBB short-edge bands by input resolution", y=1.035, fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    save_fig(fig, "fig03_short_edge_bands.png")


def write_csv(d):
    fields = [
        "split", "resolution", "group", "n_boxes",
        "short_p5", "short_p25", "short_p50", "short_p75", "short_p95", "short_mean",
        "long_p5", "long_p25", "long_p50", "long_p75", "long_p95", "long_mean",
        "lt8_count", "lt8_pct", "lt16_count", "lt16_pct", "lt32_count", "lt32_pct",
        "bin_lt8_pct", "bin_8_12_pct", "bin_12_16_pct", "bin_16_24_pct", "bin_24_32_pct",
        "bin_32_64_pct", "bin_64_128_pct", "bin_128_256_pct", "bin_ge256_pct",
    ]
    rows = []
    for split in ("train", "val"):
        for R in RES:
            for grp in GROUPS:
                e = d["splits"][split]["resolutions"][R][grp]
                s, l = e["short"], e["long"]
                t = e["short_thresholds"]
                b = {x["bin"]: x["fraction"] for x in e["short_bins"]}
                rows.append({
                    "split": split, "resolution": int(R), "group": grp, "n_boxes": e["n_boxes"],
                    "short_p5": round(s["p5"], 4), "short_p25": round(s["p25"], 4),
                    "short_p50": round(s["p50"], 4), "short_p75": round(s["p75"], 4),
                    "short_p95": round(s["p95"], 4), "short_mean": round(s["mean"], 4),
                    "long_p5": round(l["p5"], 4), "long_p25": round(l["p25"], 4),
                    "long_p50": round(l["p50"], 4), "long_p75": round(l["p75"], 4),
                    "long_p95": round(l["p95"], 4), "long_mean": round(l["mean"], 4),
                    "lt8_count": t["lt8"]["count"], "lt8_pct": round(100 * t["lt8"]["fraction"], 3),
                    "lt16_count": t["lt16"]["count"], "lt16_pct": round(100 * t["lt16"]["fraction"], 3),
                    "lt32_count": t["lt32"]["count"], "lt32_pct": round(100 * t["lt32"]["fraction"], 3),
                    "bin_lt8_pct": round(100 * b["<8"], 3),
                    "bin_8_12_pct": round(100 * b["[8,12)"], 3),
                    "bin_12_16_pct": round(100 * b["[12,16)"], 3),
                    "bin_16_24_pct": round(100 * b["[16,24)"], 3),
                    "bin_24_32_pct": round(100 * b["[24,32)"], 3),
                    "bin_32_64_pct": round(100 * b["[32,64)"], 3),
                    "bin_64_128_pct": round(100 * b["[64,128)"], 3),
                    "bin_128_256_pct": round(100 * b["[128,256)"], 3),
                    "bin_ge256_pct": round(100 * b[">=256"], 3),
                })
    p = OUT / "size_distribution_quantiles.csv"
    with p.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print("wrote", p, flush=True)


def write_summary(d):
    tr = d["splits"]["train"]["resolutions"]
    va = d["splits"]["val"]["resolutions"]
    im = d["image_stats"]["train"]
    classes = d["meta"]["classes"]
    L = []
    L.append("# 业务 5 类消融数据集：640 / 960 / 1024 / 1280 分辨率下目标尺寸分布")
    L.append("")
    L.append("## 1. 数据与统计口径")
    L.append("")
    L.append("- 数据集：`绝缘子熔断器隔离开关避雷器合并_5类消融_surgearreste1500_20261231_obb`。")
    L.append(f"- 训练集：{im['n_images']:,} 张图片、{im['n_boxes']:,} 个五类目标框；验证集 842 张、4,084 框。训练分辨率按单边输入像素 `R × R` 计，`R ∈ {{640, 960, 1024, 1280}}`。")
    L.append("- 缩放规则：按仓库当前 `engine/data/transforms/obb_transforms.py` 的 `OBBResize` 实际实现，将图像直接缩放到 `R × R`（`sx=R/W`、`sy=R/H`，不保持宽高比），并按 `engine/deim/obb_geometry.py` 的 `xyxyxyxy_to_xywhr` + `affine_obb` 最小二乘矩形拟合得到目标旋转框（OBB）。")
    L.append("- 尺寸指标：拟合后 OBB 的**短边**与**长边**（输出像素）。`短边 < 8 / 16 / 32 px` 为绝对像素阈值；百分比的分母为该类别框数。")
    L.append("- 口径边界：统计的是标签按 `OBBResize` 变换后的静态几何尺寸，**未计入 Mosaic、随机裁剪（OBBIoUCrop）、OBBZoomOut 等训练期随机增强**；这些增强会按配置与 epoch 策略进一步改变每轮看到的尺寸。")
    L.append(f"- 原图形态：训练集 {im['portrait_w_lt_h']:,} 张为竖图（W<H），{im['landscape_w_gt_h']} 张为横图；原图宽高比 W/H 的 P5/P25/P50/P75/P95 = {im['aspect_w_over_h']['p5']:.3f}/{im['aspect_w_over_h']['p25']:.3f}/{im['aspect_w_over_h']['p50']:.3f}/{im['aspect_w_over_h']['p75']:.3f}/{im['aspect_w_over_h']['p95']:.3f}。因 `OBBResize` 直接拉伸到方形，横向相对放大比例约为 H/W，故不同长宽比图片中的目标几何形状与尺寸会受影响。")
    L.append("")
    L.append("## 2. 训练集：OBB 短边分位数（像素）")
    L.append("")
    L.append("单元格为 `P50 [P25, P75]`；完整 P5/P25/P50/P75/P95/均值与长边分位数见 `size_distribution_quantiles.csv`。")
    L.append("")
    L.append("| 类别（框数） | 640 | 960 | 1024 | 1280 |")
    L.append("|---|---|---|---|---|")
    for g in GROUPS:
        n = tr["640"][g]["n_boxes"]
        L.append("| " + (CN[g] if g == "all" else f"`{g}`") + f"（{n:,}） | "
                 + " | ".join(fmt_q(tr[R][g]["short"]) for R in RES) + " |")
    L.append("")
    L.append("![OBB 短边累积分布](fig01_short_edge_cdf.png)")
    L.append("")
    L.append("![OBB 短边与长边中位数及四分位距](fig02_obb_edge_iqr.png)")
    L.append("")
    L.append("## 3. 训练集：短边小于 8 px 与 16 px 的占比")
    L.append("")
    L.append("### 3.1 短边 < 8 px")
    L.append("")
    L.append("| 类别 | 640 | 960 | 1024 | 1280 |")
    L.append("|---|---|---|---|---|")
    for g in GROUPS:
        cells = []
        for R in RES:
            t = tr[R][g]["short_thresholds"]["lt8"]
            cells.append(f"{100*t['fraction']:.2f}% ({t['count']:,})")
        L.append("| " + (CN[g] if g == "all" else f"`{g}`") + " | " + " | ".join(cells) + " |")
    L.append("")
    L.append("### 3.2 短边 < 16 px")
    L.append("")
    L.append("| 类别 | 640 | 960 | 1024 | 1280 |")
    L.append("|---|---|---|---|---|")
    for g in GROUPS:
        cells = []
        for R in RES:
            t = tr[R][g]["short_thresholds"]["lt16"]
            cells.append(f"{100*t['fraction']:.2f}% ({t['count']:,})")
        L.append("| " + (CN[g] if g == "all" else f"`{g}`") + " | " + " | ".join(cells) + " |")
    L.append("")
    L.append("### 3.3 短边四段分布")
    L.append("")
    L.append("分段为 `<8 px`、`[8,16) px`、`[16,32) px`、`>=32 px`。")
    L.append("")
    L.append("![不同分辨率下 OBB 短边分段占比](fig03_short_edge_bands.png)")
    L.append("")
    L.append("完整细分桶（`<8`、`[8,12)`、`[12,16)`、`[16,24)`、`[24,32)`、`[32,64)`、`[64,128)`、`[128,256)`、`>=256`）见 CSV 与 JSON。")
    L.append("")
    L.append("## 4. 训练集：OBB 长边中位数（像素）")
    L.append("")
    L.append("| 类别 | 640 | 960 | 1024 | 1280 |")
    L.append("|---|---|---|---|---|")
    for g in GROUPS:
        L.append("| " + (CN[g] if g == "all" else f"`{g}`") + " | "
                 + " | ".join(f"{tr[R][g]['long']['p50']:.2f}" for R in RES) + " |")
    L.append("")
    L.append("## 5. 验证集一致性检查")
    L.append("")
    L.append("验证集与训练集来自同一五类映射和相同 `OBBResize` 规则；其总体短边分布接近训练集：")
    L.append("")
    L.append("| 分辨率 | 验证集框数 | 短边 P50 [P25, P75] | 短边 <8 px | 短边 <16 px | 长边 P50 |")
    L.append("|---|---|---|---|---|---|")
    for R in RES:
        e = va[R]["all"]
        s = e["short"]
        t = e["short_thresholds"]
        L.append(f"| {R} | {e['n_boxes']:,} | {s['p50']:.2f} [{s['p25']:.2f}, {s['p75']:.2f}] | "
                 f"{100*t['lt8']['fraction']:.2f}% | {100*t['lt16']['fraction']:.2f}% | {e['long']['p50']:.2f} |")
    L.append("")
    L.append("## 6. 主要结果")
    L.append("")
    L.append("1. **分辨率之间是确定性的线性缩放关系**（在相同的直接方形缩放下）：训练集总体短边中位数为 13.09 / 19.64 / 20.95 / 26.19 px（640 / 960 / 1024 / 1280），相对 640 分别为 1.500× / 1.600× / 2.000×。各分位数均按同一比例变化；分辨率改变不改变类别之间的相对大小顺序，只改变落入绝对像素阈值的比例。")
    L.append("2. **类别尺寸差异明显**：`jyz_shackle` 最小（640 下短边中位 7.15 px，63.15% 的框短边 <8 px、94.86% <16 px）；`drop_outfuse` 和 `surgearreste_outfuse` 最大（640 下中位 19.70 / 16.31 px，<8 px 占 1.17% / 1.79%）；`jyz_pin`（13.52 px）与 `surgearreste`（11.62 px）居中，但 `surgearreste` 的 <8 px 占比为 17.57%，明显高于 `jyz_pin` 的 4.23%。")
    L.append("3. **提高分辨率对最小类别仍有大量小尺寸目标**：总体 <8 px 占比从 640 的 16.45% 降至 960 的 2.56%、1024 的 1.68%、1280 的 0.33%；<16 px 占比从 66.07% 降至 32.59%、28.61%、16.45%。但 `jyz_shackle` 在 1024 下仍有 77.97% 的框 <16 px（8.58% <8 px），到 1280 仍有 63.15% <16 px；仅提高输入分辨率不能使该类别成为常规中大尺寸目标。")
    L.append("4. **直接拉伸口径提醒**：当前 `OBBResize` 不是保比例缩放。以 640 为例，若按长边等比缩放参考，总体短边中位约 9.99 px、<16 px 占 82.2%，小于实际直接方形拉伸得到的 13.09 px、66.07%；因此本表反映的是当前训练代码实际输入下的静态目标尺寸，不能直接等同于保比例 resize 或带随机增强后的尺寸分布。")
    L.append("")
    L.append("## 7. 复现与文件")
    L.append("")
    L.append("- 计算脚本：`tools/analysis/jyz/size_distribution.py`；汇总与绘图脚本：`tools/analysis/jyz/make_size_distribution_assets.py`。")
    L.append("- 原始指标：`size_distribution.json`；逐类完整分位数与分桶：`size_distribution_quantiles.csv`。")
    L.append("- 图表：`fig01_short_edge_cdf.png`、`fig02_obb_edge_iqr.png`、`fig03_short_edge_bands.png`。")
    L.append("")
    (OUT / "size_distribution_summary.md").write_text("\n".join(L), encoding="utf-8")
    print("wrote", OUT / "size_distribution_summary.md", flush=True)


def main():
    d = load()
    shutil.copyfile(SRC, OUT / "size_distribution.json")
    write_csv(d)
    fig_cdf(d)
    fig_edges_iqr(d)
    fig_bands(d)
    write_summary(d)


if __name__ == "__main__":
    main()
