#!/usr/bin/env python3
"""Figures for the 90-epoch failure-chain / mechanism-signature diagnostics."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

matplotlib.rcParams["font.sans-serif"] = ["WenQuanYi Zen Hei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False
matplotlib.rcParams["figure.dpi"] = 110
matplotlib.rcParams["savefig.dpi"] = 170
matplotlib.rcParams["axes.spines.top"] = False
matplotlib.rcParams["axes.spines.right"] = False
matplotlib.rcParams["axes.grid"] = True
matplotlib.rcParams["axes.axisbelow"] = True
matplotlib.rcParams["grid.alpha"] = 0.25
matplotlib.rcParams["grid.linestyle"] = "--"

REPO = Path("/mnt/d/cx/thired/deimv2_daod")
OUT = REPO / "out/dota_study/90ep_chain"
ASSETS = REPO / "docs/engineering/assets/20261230_90ep_chain"
ASSETS.mkdir(parents=True, exist_ok=True)
Q = REPO / "out/dota_study/q_supplement"
LABELS = ["<8", "[8,12)", "[12,16)", "[16,24)", "[24,32)", ">=32"]
BIN_LABELS = ["<8px", "[8,12)", "[12,16)", "[16,24)", "[24,32)", ">=32px"]
MODELS = ["sfz", "d1_sch1", "d1_sch2", "d2_tinyformer", "d3_qrefiner", "d5_dpgs"]
SHORT = {"sfz": "baseline s_fz", "d1_sch1": "d1_sch1 LtR", "d1_sch2": "d1_sch2 LtD",
         "d2_tinyformer": "d2 PBM", "d3_qrefiner": "d3 QCR", "d5_dpgs": "d5 DPGS"}
COLORS = {"sfz": "#7F7F7F", "d1_sch1": "#0072B2", "d1_sch2": "#D55E00",
          "d2_tinyformer": "#009E73", "d3_qrefiner": "#CC79A7", "d5_dpgs": "#E69F00"}
MARKERS = {"sfz": "o", "d1_sch1": "s", "d1_sch2": "^", "d2_tinyformer": "D",
           "d3_qrefiner": "v", "d5_dpgs": "P"}
BIN_COLORS = ["#1f77b4", "#2ca02c", "#17becf", "#ff7f0e", "#d62728", "#9467bd"]
STAGES = ["E", "R", "pre", "L0", "L1", "L2", "L3", "L4", "L5", "final"]


def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def save(fig, name):
    p = ASSETS / name
    fig.savefig(p, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", p, flush=True)


def forest_plot(ax, entries, value_key="point_diff", ci_key="ci95_diff", scale=100.0,
                colors=None, labels=None, title="", xlabel="Δ (pp)", show_vals=True,
                offset_map=None):
    n = len(entries)
    for i, e in enumerate(entries):
        y = n - 1 - i
        v = scale * e[value_key]
        lo, hi = [scale * x for x in e[ci_key]]
        c = e.get("color", "#333333")
        ax.errorbar(v, y, xerr=[[v - lo], [hi - v]], fmt="o", color=c, capsize=2.2,
                    markersize=4.5, lw=1.2)
        if show_vals:
            txt = f"{v:+.2f}"
            ax.text(hi + 0.25, y, txt, va="center", fontsize=6.4, color=c)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_yticks(range(n))
    ax.set_yticklabels(list(reversed(labels)) if labels else [""] * n, fontsize=7.5)
    ax.set_xlabel(xlabel, fontsize=8)
    ax.set_title(title, fontsize=9, loc="left")


def fig_overall_ap_ci(apboot):
    if not apboot:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for ax, metric, title in [(axes[0], "overall_AP50", "Overall AP50 (COCO-101, ProbIoU)"),
                              (axes[1], "overall_mAP50_95", "Overall mAP50-95")]:
        entries, labels = [], []
        for m in MODELS[1:]:
            for ck, mk in [("last", "o"), ("best2", "s")]:
                key = f"{m}__{ck}__vs__sfz"
                if key not in apboot:
                    continue
                e = apboot[key][metric]
                entries.append({"point_diff": e["point_diff"], "ci95_diff": e["ci95_diff"],
                                "color": COLORS[m]})
                labels.append(f"{SHORT[m]} · {ck}")
        # custom forest to preserve order and markers
        for i, e in enumerate(entries):
            y = len(entries) - 1 - i
            v = 100 * e["point_diff"]
            lo, hi = [100 * x for x in e["ci95_diff"]]
            mk = "o" if labels[i].endswith("last") else "s"
            filled = labels[i].endswith("last")
            ax.errorbar(v, y, xerr=[[v - lo], [hi - v]], fmt=mk, color=e["color"],
                        capsize=2.2, markersize=4.8, lw=1.2,
                        markerfacecolor=e["color"] if filled else "white",
                        markeredgewidth=1.2)
            ax.text(hi + 0.18, y, f"{v:+.2f}", va="center", fontsize=6.6, color=e["color"])
        ax.axvline(0, color="black", lw=0.8)
        ax.set_yticks(range(len(entries)))
        ax.set_yticklabels(list(reversed(labels)), fontsize=7.3)
        ax.set_xlabel("Δ vs baseline s_fz, same checkpoint (pp); 95% CI", fontsize=8)
        ax.set_title(title + "\n实心=last，空心=best_stg2", fontsize=9, loc="left")
    fig.suptitle("90-epoch DEIM 方案：对基线的配对 cluster-bootstrap 差（B=2000, 377 张源图）", fontsize=11)
    fig.tight_layout()
    save(fig, "fig01_overall_ap_ci.png")


def fig_size_ap_ci(apboot):
    if not apboot:
        return
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.6))
    for bi, (ax, lab) in enumerate(zip(axes.ravel(), LABELS)):
        entries, labels = [], []
        for m in MODELS[1:]:
            for ck in ("last", "best2"):
                key = f"{m}__{ck}__vs__sfz"
                if key not in apboot:
                    continue
                e = apboot[key][f"size_AP50_{lab}"]
                entries.append({"point_diff": e["point_diff"], "ci95_diff": e["ci95_diff"],
                                "color": COLORS[m],
                                "last": ck == "last"})
                labels.append(f"{SHORT[m]} · {ck}")
        for i, e in enumerate(entries):
            y = len(entries) - 1 - i
            v = 100 * e["point_diff"]
            lo, hi = [100 * x for x in e["ci95_diff"]]
            ax.errorbar(v, y, xerr=[[v - lo], [hi - v]],
                        fmt="o" if e["last"] else "s", color=e["color"], capsize=1.8,
                        markersize=4.2, lw=1.0,
                        markerfacecolor=e["color"] if e["last"] else "white")
        ax.axvline(0, color="black", lw=0.8)
        ax.set_yticks(range(len(entries)))
        ax.set_yticklabels(list(reversed(labels)), fontsize=6.4)
        ax.set_title(f"Δ AP50 · {lab} px", fontsize=9, loc="left")
        ax.set_xlabel("pp (95% CI)", fontsize=7.5)
    fig.suptitle("六档 AP50：方案 - 基线（同 ckpt 配对；B=2000 源图 cluster bootstrap；ProbIoU 口径）", fontsize=11)
    fig.tight_layout()
    save(fig, "fig02_size_ap50_ci.png")


def fig_funnel(summary, base):
    gb = base["g_bin6"].astype(int)
    t_center = base["g_vit_centers_in_poly"] > 0
    fig, axes = plt.subplots(2, 3, figsize=(14.2, 8.2))
    xs = np.arange(1 + len(STAGES))
    for ax, m in zip(axes.ravel(), MODELS):
        f = summary[m]["last"]["funnel"]
        for bi, lab in enumerate(LABELS):
            ys = [100 * t_center[gb == bi].mean()]
            for st in STAGES:
                ys.append(100 * f[st]["by_bin"][lab]["covered_rate"])
            ax.plot(xs, ys, marker="o", ms=2.8, lw=1.2, color=BIN_COLORS[bi], label=BIN_LABELS[bi])
        ax.set_title(SHORT[m] + "（last）", fontsize=9, loc="left")
        ax.set_xticks(xs)
        ax.set_xticklabels(["T"] + STAGES, fontsize=7, rotation=0)
        ax.set_ylim(0, 105)
        ax.set_ylabel("GT 覆盖率 %", fontsize=8)
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, fontsize=8, frameon=False)
    fig.suptitle("逐级失效漏斗（精确凸多边形 IoU≥0.5，GT 级；T=ViT/16 有中心落入 GT，E=top-300 encoder 框，R=query_refiner 后初始参考框，final=最终 300 框）", fontsize=10)
    fig.tight_layout(rect=(0, 0.045, 1, 0.96))
    save(fig, "fig03_funnel_by_bin.png")


def fig_funnel_delta(boot):
    if not boot:
        return
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 5.2))
    for ax, (scope, title) in zip(axes, [("all", "全体 GT"), ("b0", "<8px"), ("b1", "[8,12)px")]):
        xs = np.arange(len(STAGES))
        for m in MODELS[1:]:
            key = f"{m}__last__vs__sfz"
            if key not in boot:
                continue
            vals, los, his = [], [], []
            for st in STAGES:
                e = boot[key].get(f"cov_{st}_{scope}")
                if e is None and scope == "b0":
                    e = boot[key].get(f"cov_{st}_<8")
                if e is None and scope == "b1":
                    e = boot[key].get(f"cov_{st}_[8,16)")
                if e is None:
                    vals.append(np.nan); los.append(np.nan); his.append(np.nan); continue
                vals.append(100 * e["point_diff"])
                los.append(100 * (e["point_diff"] - e["ci95_diff"][0]))
                his.append(100 * (e["ci95_diff"][1] - e["point_diff"]))
            ax.errorbar(xs, vals, yerr=[los, his], fmt="-o", ms=3.5, lw=1.2,
                        capsize=2, color=COLORS[m], label=SHORT[m])
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xticks(xs)
        ax.set_xticklabels(STAGES, fontsize=7.5)
        ax.set_title(title + "：Δ 覆盖率（last - baseline）", fontsize=9, loc="left")
        ax.set_ylabel("pp, 95% CI", fontsize=8)
    axes[0].legend(fontsize=7, loc="best")
    fig.suptitle("逐级覆盖率配对差（精确多边形口径，last；cluster bootstrap B=2000）", fontsize=11)
    fig.tight_layout()
    save(fig, "fig04_funnel_delta_ci.png")


def per_image_arrays(m, ck, name):
    p = OUT / f"aggregates/{m}_{ck}_per_image.npz"
    if not p.exists():
        return None
    z = np.load(p)
    return z[name] if name in z.files else None


def fig_mechanism_overview(summary, boot, base):
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 8.2))
    # (a) d1_sch1 residual distribution
    ax = axes[0, 0]
    v = per_image_arrays("d1_sch1", "last", "m_rms_resid")
    if v is not None:
        ax.hist(v, bins=35, color=COLORS["d1_sch1"], alpha=0.8)
        ax.axvline(np.mean(v), color="black", ls="--", lw=1)
        ax.text(0.02, 0.95, f"mean={np.mean(v):.3f}\nmedian={np.median(v):.3f}\n"
                f"mean|resid|={summary['d1_sch1']['last']['mechanism_scalars']['m_mean_abs_resid']['mean']:.3f}\n"
                f"grad in→out {summary['d1_sch1']['last']['mechanism_scalars']['m_grad_in']['mean']:.3f}→"
                f"{summary['d1_sch1']['last']['mechanism_scalars']['m_grad_out']['mean']:.3f}",
                transform=ax.transAxes, va="top", fontsize=7.3)
    ax.set_title("a) d1_sch1 ResizerNet 残差幅值（每 patch）", fontsize=9, loc="left")
    ax.set_xlabel("rms(x_out - x_in)，归一化输入空间", fontsize=7.5)
    ax.set_ylabel("patch 数", fontsize=7.5)
    # (b) d2 PBM F2 share
    ax = axes[0, 1]
    v = per_image_arrays("d2_tinyformer", "last", "m_pbm_f2_share")
    v2 = per_image_arrays("d2_tinyformer", "last", "m_pbm_f2_over_base")
    if v is not None:
        ax.hist(v, bins=35, color=COLORS["d2_tinyformer"], alpha=0.8, label="f2_share")
        ax.axvline(np.mean(v), color="black", ls="--", lw=1)
        ax.text(0.02, 0.95, f"f2_share mean={np.mean(v):.3f}, median={np.median(v):.3f}\n"
                f"f2_over_base mean={np.mean(v2):.3f}, median={np.median(v2):.3f}\n"
                f"p3_cat_rms={summary['d2_tinyformer']['last']['mechanism_scalars'].get('m_pbm_p3_cat_rms',{}).get('mean',float('nan')):.3f}",
                transform=ax.transAxes, va="top", fontsize=7.3)
    ax.set_title("b) d2_tinyformer PBM：F2 旁路贡献（每 patch）", fontsize=9, loc="left")
    ax.set_xlabel("‖F2_down‖ / (‖base‖ + ‖F2_down‖)", fontsize=7.5)
    ax.set_ylabel("patch 数", fontsize=7.5)
    # (c) d3 E/R/final by bin
    ax = axes[0, 2]
    f = summary["d3_qrefiner"]["last"]["funnel"]
    xs = np.arange(6)
    for st, c in [("E", "#555555"), ("R", COLORS["d3_qrefiner"]), ("final", "#009E73")]:
        ys = [100 * f[st]["by_bin"][l]["covered_rate"] for l in LABELS]
        ax.plot(xs, ys, marker="o", ms=4, lw=1.4, color=c, label=st)
    ax.set_xticks(xs); ax.set_xticklabels(BIN_LABELS, fontsize=7.2)
    ax.set_ylabel("覆盖率 %", fontsize=8)
    ax.legend(fontsize=7)
    ax.set_title("c) d3 QCR：E→R→final 覆盖率（last）", fontsize=9, loc="left")
    # (d) d3 query residual pre→post IoU and delta_box distribution
    ax = axes[1, 0]
    sh = sorted((OUT / "shards/d3_qrefiner/last").glob("shard_*.npz"))
    if sh:
        arr = np.concatenate([np.load(s)["q_pre_post_iou"] for s in sh])
        ax.hist(arr, bins=40, color=COLORS["d3_qrefiner"], alpha=0.8)
        ax.axvline(np.median(arr), color="black", ls="--", lw=1)
        ax.text(0.02, 0.95, f"median={np.median(arr):.3f}\nmean={np.mean(arr):.3f}\n"
                "R 框相对 E 的移动已在 c) 体现", transform=ax.transAxes, va="top", fontsize=7.2)
    ax.set_title("d) d3 QCR：pre→post 参考框 IoU 分布（全部 query）", fontsize=9, loc="left")
    ax.set_xlabel("IoU(pre_ref, post_ref)", fontsize=7.5)
    ax.set_ylabel("query 数", fontsize=7.5)
    # (e) d5 selection stacked (last)
    ax = axes[1, 1]
    models_plot = ["sfz", "d5_dpgs"]
    data = np.array([[summary[m]["last"]["selection"]["level_fraction"]["0"],
                      summary[m]["last"]["selection"]["level_fraction"]["1"],
                      summary[m]["last"]["selection"]["level_fraction"]["2"]] for m in models_plot])
    bottom = np.zeros(len(models_plot))
    for j, lab in enumerate(["P3", "P4", "P5"]):
        ax.bar(range(len(models_plot)), 100 * data[:, j], bottom=bottom, label=lab,
               color=["#4c78a8", "#f58518", "#54a24b"][j])
        bottom += 100 * data[:, j]
    ax.set_xticks(range(len(models_plot))); ax.set_xticklabels(["baseline", "d5 DPGS r=.25"], fontsize=8)
    ax.set_ylim(0, 105); ax.set_ylabel("选中 query 的层级占比 %", fontsize=8)
    ax.legend(fontsize=7, ncol=3, loc="lower right")
    ax.text(0.02, 0.95, "d5 tiny_mask=75/patch\nP3 占比 96.77%→80.95%", transform=ax.transAxes,
            va="top", fontsize=7.4)
    ax.set_title("e) d5 DPGS：quota 改变 query 的层级构成", fontsize=9, loc="left")
    # (f) zero-center token support by bin (last)
    ax = axes[1, 2]
    xs = np.arange(6)
    for m in MODELS:
        tb = summary[m]["last"]["token_support"]["by_bin"]
        ys = [100 * tb[l]["vit_centers_zero_frac"] for l in LABELS]
        ax.plot(xs, ys, marker=MARKERS[m], ms=3.6, lw=1.2, color=COLORS[m], label=SHORT[m])
    ax.set_xticks(xs); ax.set_xticklabels(BIN_LABELS, fontsize=7.2)
    ax.set_ylabel("无 ViT/16 token 中心落在 GT 内的比例 %", fontsize=8)
    ax.legend(fontsize=6.2, loc="upper right")
    ax.set_title("f) 小目标 token 支撑缺口（ViT/16）", fontsize=9, loc="left")
    fig.suptitle("机制签名总览（last；分布均为 per-patch/per-query 的冻结权重推理观察）", fontsize=11)
    fig.tight_layout()
    save(fig, "fig05_mechanism_overview.png")


def fig_gt_outcomes(summary):
    fig, axes = plt.subplots(2, 3, figsize=(14.2, 8.0))
    cats = ["TP", "CLASS", "LOC", "MISS"]
    cols = ["#2c7bb6", "#fdae61", "#abd9e9", "#d7191c"]
    xs = np.arange(6)
    for ax, m in zip(axes.ravel(), MODELS):
        g = summary[m]["last"]["gt_final_outcomes"]
        bottom = np.zeros(6)
        for cat, c in zip(cats, cols):
            vals = np.array([100 * g[cat]["by_bin"][l]["rate"] for l in LABELS])
            ax.bar(xs, vals, bottom=bottom, color=c, label=cat, width=0.7)
            bottom += vals
        ax.set_xticks(xs); ax.set_xticklabels(BIN_LABELS, fontsize=7, rotation=15)
        ax.set_ylim(0, 105); ax.set_ylabel("GT 占比 %", fontsize=8)
        ax.set_title(SHORT[m] + "（last）", fontsize=9, loc="left")
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.suptitle("GT 最终结局（官方 top-300，score≥0.01；精确多边形 IoU；TP/异类匹配 CLASS/定位错 LOC/未命中 MISS）", fontsize=10)
    fig.tight_layout(rect=(0, 0.045, 1, 0.96))
    save(fig, "fig06_gt_outcomes.png")


def fig_pred_errors(summary):
    fig, ax = plt.subplots(figsize=(9.8, 4.6))
    comps = [("TP", "#2c7bb6"), ("CLASS", "#fdae61"), ("LOC", "#abd9e9"),
             ("DUP", "#e78ac3"), ("BG_other", "#bdbdbd"), ("high_BG", "#d7191c")]
    xs = np.arange(len(MODELS))
    bottom = np.zeros(len(MODELS))
    for name, c in comps:
        vals = []
        for m in MODELS:
            p = summary[m]["last"]["pred_outcomes"]
            if name == "BG_other":
                v = p["BG"]["per_patch"] - p["high_bg"]["per_patch"]
            elif name == "high_BG":
                v = p["high_bg"]["per_patch"]
            else:
                v = p[name]["per_patch"]
            vals.append(v)
        ax.bar(xs, vals, bottom=bottom, color=c, label=name, width=0.62)
        bottom += np.array(vals)
    ax.set_xticks(xs); ax.set_xticklabels([SHORT[m] for m in MODELS], fontsize=8)
    ax.set_ylabel("per patch 预测数（score≥0.01）", fontsize=8)
    ax.legend(fontsize=7.5, ncol=3, loc="upper right")
    ax.set_title("预测端错误构成（last；官方 top-300，eligible≥0.01；低分 BG<0.01 的 ~202 条未画）", fontsize=9.5)
    fig.tight_layout()
    save(fig, "fig07_pred_errors.png")


def fig_d3_refiner(summary):
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 7.8))
    ax = axes[0, 0]
    f = summary["d3_qrefiner"]["last"]["funnel"]
    xs = np.arange(6)
    for st, c in [("E", "#555555"), ("R", COLORS["d3_qrefiner"]), ("pre", "#1b9e77"),
                  ("L0", "#7570b3"), ("final", "#d95f02")]:
        ys = [100 * f[st]["by_bin"][l]["covered_rate"] for l in LABELS]
        ax.plot(xs, ys, marker="o", ms=3.6, lw=1.3, color=c, label=st)
    ax.set_xticks(xs); ax.set_xticklabels(BIN_LABELS, fontsize=7, rotation=12)
    ax.set_ylabel("GT 覆盖率 %", fontsize=8); ax.legend(fontsize=7, ncol=2)
    ax.set_title("a) d3 QCR：各阶段 GT 覆盖率（last）", fontsize=9, loc="left")
    sh = sorted((OUT / "shards/d3_qrefiner/last").glob("shard_*.npz"))
    if sh:
        pre_post = np.concatenate([np.load(s)["q_pre_post_iou"] for s in sh])
        dbox = np.concatenate([np.load(s)["q_delta_box_px"] for s in sh])
        dwh = np.concatenate([np.load(s)["q_delta_box_px"] for s in sh])
        ax = axes[0, 1]
        ax.hist(pre_post, bins=40, color=COLORS["d3_qrefiner"], alpha=0.85)
        ax.axvline(np.median(pre_post), color="black", ls="--", lw=1)
        ax.text(0.02, 0.95, f"median={np.median(pre_post):.3f}\nmean={np.mean(pre_post):.3f}\n"
                f"query 数={len(pre_post):,}", transform=ax.transAxes, va="top", fontsize=7.4)
        ax.set_title("b) d3 QCR：pre→post 参考框 IoU 分布", fontsize=9, loc="left")
        ax.set_xlabel("IoU(pre_ref, post_ref)", fontsize=7.5); ax.set_ylabel("query 数", fontsize=7.5)
        ax = axes[1, 0]
        rng = np.random.default_rng(0)
        idx = rng.choice(len(dbox), size=min(30000, len(dbox)), replace=False)
        ax.scatter(dbox[idx], pre_post[idx], s=1.5, alpha=0.25, color=COLORS["d3_qrefiner"], rasterized=True)
        ax.set_xlabel("参考框位移 ‖Δ center/wh‖ (px)", fontsize=7.5)
        ax.set_ylabel("pre→post IoU", fontsize=7.5)
        ax.set_title("c) d3 QCR：位移越大，参考框变化越大", fontsize=9, loc="left")
        ax = axes[1, 1]
        bins = [-2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.5, 4.5]
        ax.hist(np.clip(dbox, -2, 6), bins=50, color=COLORS["d3_qrefiner"], alpha=0.85)
        ax.axvline(np.mean(dbox), color="black", ls="--", lw=1)
        ax.text(0.02, 0.95, f"mean={np.mean(dbox):.2f}px\nmedian={np.median(dbox):.2f}px",
                transform=ax.transAxes, va="top", fontsize=7.4)
        ax.set_title("d) d3 QCR：参考框位移分布（全部 query）", fontsize=9, loc="left")
        ax.set_xlabel("‖Δcenter, Δwh‖ (px)", fontsize=7.5); ax.set_ylabel("query 数", fontsize=7.5)
    fig.suptitle("d3_qrefiner（QCR）机制签名：E 不动、R 被改写、最终框重新恢复", fontsize=11)
    fig.tight_layout()
    save(fig, "fig08_d3_refiner.png")


def fig_sch2_mechanism(summary, base):
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 7.8))
    mech = summary["d1_sch2"]["last"]["d1_sch2_gt_mechanism"]
    xs = np.arange(6)
    ax = axes[0, 0]
    for key, c, lab in [("g_size_gain", "#D55E00", "短边放大倍数 (size_gain)"),
                        ("g_mag_center", "#0072B2", "局部放大率 mag_center"),
                        ("g_density_center_ratio", "#009E73", "中心密度比")]:
        med = [mech[key]["by_bin"][l]["median"] for l in LABELS]
        ax.plot(xs, med, marker="o", ms=3.8, lw=1.3, color=c, label=lab + "（median）")
    ax.axhline(1.0, color="black", lw=0.8)
    ax.set_xticks(xs); ax.set_xticklabels(BIN_LABELS, fontsize=7, rotation=12)
    ax.set_ylim(0.99, 1.07)
    ax.set_ylabel("相对恒等映射的比值（1.0=不变）", fontsize=8)
    ax.legend(fontsize=6.8, loc="upper left")
    ax.set_title("a) d1_sch2：GT 处变形量中位数（last）", fontsize=9, loc="left")
    ax.text(0.02, 0.60, f"整体 mean size_gain={mech['g_size_gain']['mean']:.3f}, median={mech['g_size_gain']['median']:.3f}\n"
            f"max={mech['g_size_gain']['max']:.1f}；fold_rate={mech['fold_rate_gt_center']:.3f}",
            transform=ax.transAxes, va="top", fontsize=7.1)
    ax = axes[0, 1]
    ax.hist([mech["g_size_gain"]["median"]], bins=10)  # placeholder to keep axis
    ax.clear()
    # recompute distribution from shards
    sh = sorted((OUT / "shards/d1_sch2/last").glob("shard_*.npz"))
    if sh:
        gain = np.concatenate([np.load(s)["g_size_gain"] for s in sh])
        mag = np.concatenate([np.load(s)["g_mag_center"] for s in sh])
        ax.hist(np.clip(gain, 0.9, 1.2), bins=60, color=COLORS["d1_sch2"], alpha=0.8, label="size_gain")
        ax.axvline(1.0, color="black", lw=0.8)
        frac = float(((gain >= 0.99) & (gain <= 1.01)).mean())
        ax.text(0.02, 0.95, f"|size_gain-1|≤1% 的 GT 占 {100*frac:.1f}%\n"
                f"p99={np.percentile(gain,99):.3f}；max={gain.max():.2f}\n"
                f"mag_center median={np.median(mag):.4f}，p95={np.percentile(mag,95):.4f}",
                transform=ax.transAxes, va="top", fontsize=7.2)
    ax.set_title("b) d1_sch2：逐 GT size_gain 分布（截断到 0.9–1.2 显示）", fontsize=9, loc="left")
    ax.set_xlabel("size_gain（warped/原始 GT 短边比）", fontsize=7.5); ax.set_ylabel("GT 数", fontsize=7.5)
    ax = axes[1, 0]
    f = summary["d1_sch2"]["last"]["funnel"]
    aug = [100 * f["E"]["by_bin"][l]["covered_rate"] for l in LABELS]
    nmod_cov = np.zeros((6, 2), dtype=np.float64)
    if sh:
        gbin = np.concatenate([np.load(s)["g_bin6"] for s in sh]).astype(int)
        giou = np.concatenate([np.load(s)["g_iou_nmod_E"] for s in sh])
        for b in range(6):
            m = gbin == b
            nmod_cov[b] = [m.sum(), (giou[m] >= 0.5).sum()]
    mod = [100 * nmod_cov[b, 1] / max(1, nmod_cov[b, 0]) for b in range(6)]
    ax.plot(xs, aug, marker="o", ms=4, lw=1.4, color=COLORS["d1_sch2"], label="N_aug（映射回输入空间）")
    ax.plot(xs, mod, marker="s", ms=4, lw=1.4, color="#555555", label="N_mod（变形空间内部）")
    ax.set_xticks(xs); ax.set_xticklabels(BIN_LABELS, fontsize=7, rotation=12)
    ax.set_ylabel("E 阶段覆盖率 %", fontsize=8); ax.legend(fontsize=7)
    ax.set_title("c) d1_sch2：E 覆盖率 N_aug vs N_mod（last）", fontsize=9, loc="left")
    ax = axes[1, 1]
    # density/image visualization is rendered separately as vis_d1_sch2_density.png
    p = OUT / "probes" / "vis_d1_sch2_density.png"
    if p.exists():
        img = plt.imread(str(p))
        ax.imshow(img)
        ax.axis("off")
        ax.set_title("d) 代表样本：原图 / 密度 / sampling grid / warped 图", fontsize=9, loc="left")
    else:
        ax.text(0.5, 0.5, "vis_d1_sch2_density.png\n（探针尚未完成）", ha="center", va="center")
        ax.axis("off")
    fig.suptitle("d1_sch2（LtD）机制签名：密度场接近均匀、逐 GT 变形接近恒等，仅少数尾样本被放大", fontsize=11)
    fig.tight_layout()
    save(fig, "fig09_sch2_mechanism.png")


def fig_selection_levels(summary):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), sharey=True)
    for ax, ck in zip(axes, ["last", "best2"]):
        fracs = []
        for m in MODELS:
            s = summary[m][ck]["selection"]
            lf = s["level_fraction"]
            fracs.append([lf["0"], lf["1"], lf["2"]])
        fracs = np.array(fracs)
        bottom = np.zeros(len(MODELS))
        for j, lab in enumerate(["P3", "P4", "P5"]):
            ax.bar(range(len(MODELS)), 100 * fracs[:, j], bottom=bottom, label=lab,
                   color=["#4c78a8", "#f58518", "#54a24b"][j])
            bottom += 100 * fracs[:, j]
        ax.set_xticks(range(len(MODELS)))
        ax.set_xticklabels([SHORT[m] for m in MODELS], fontsize=7, rotation=18)
        ax.set_ylim(0, 105)
        ax.set_title(f"选中 query 的层级构成（{ck}）", fontsize=9, loc="left")
        for i, m in enumerate(MODELS):
            tm = summary[m][ck]["selection"].get("tiny_mask_count_per_patch", 0)
            ax.text(i, 102, f"tiny={tm:.0f}", ha="center", fontsize=6.5)
    axes[0].set_ylabel("占比 %", fontsize=8)
    axes[1].legend(fontsize=7, loc="lower right", ncol=3)
    fig.suptitle("d5 DPGS 的 tiny quota 将 P3 选择占比显著压低；d2/d3/d1_sch2/d1_sch1 无 quota（tiny=0）", fontsize=10)
    fig.tight_layout()
    save(fig, "fig10_selection_levels.png")


def fig_d5_rescue(probe):
    if not probe or "gt_e_coverage" not in probe:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.4))
    stats = probe["gt_e_coverage"]
    scopes = ["<8", "[8,12)", "[12,16)", "[16,24)", "[24,32)", ">=32"]
    xs = np.arange(len(scopes))
    labels = scopes
    rescued = np.array([100 * stats[s]["rescued_rate"] for s in scopes])
    harmed = np.array([100 * stats[s]["harmed_rate"] for s in scopes])
    ax = axes[0]
    ax.bar(xs - 0.18, rescued, width=0.36, color="#009E73", label="rescued（r=0 覆盖、官方 r=.25 不覆盖）")
    ax.bar(xs + 0.18, -harmed, width=0.36, color="#d7191c", label="harmed（官方覆盖、r=0 不覆盖）")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(xs); ax.set_xticklabels(labels, fontsize=7, rotation=12)
    ax.set_ylabel("占该档 GT 比例 %", fontsize=8)
    ax.legend(fontsize=6.8, loc="upper right")
    ax.set_title("a) 与真实无 quota（r=0）相比的 E 覆盖变化", fontsize=9, loc="left")
    ax = axes[1]
    names = ["rescued", "harmed", "both", "neither"]
    tp = [np.nan if stats["all"]["outcomes"][n]["final_TP_rate"] is None
          else 100 * stats["all"]["outcomes"][n]["final_TP_rate"] for n in names]
    ns = [stats["all"]["outcomes"][n]["n"] for n in names]
    ax.bar(range(4), tp, color=["#009E73", "#d7191c", "#2c7bb6", "#999999"])
    ax.set_xticks(range(4)); ax.set_xticklabels([f"{n}\n(n={k})" for n, k in zip(names, ns)], fontsize=7.5)
    ax.set_ylim(0, 105); ax.set_ylabel("最终 GT 结局 TP 率 %", fontsize=8)
    for i, v in enumerate(tp):
        if np.isfinite(v):
            ax.text(i, v + 1, f"{v:.1f}", ha="center", fontsize=7.5)
    ax.set_title("b) rescued/harmed 与最终 TP（全 GT；官方 r=.25）", fontsize=9, loc="left")
    cov = stats["all"]
    fig.suptitle(f"d5 DPGS 同权重 quota 扫描（last；r=0 显式关闭 → 官方 r=.25）：E 覆盖 {100*cov['base_cov_rate']:.2f}%→{100*cov['official_cov_rate']:.2f}%（Δ {100*cov['delta_cov']:+.2f}pp）",
                 fontsize=10)
    fig.tight_layout()
    save(fig, "fig11_d5_rescue.png")


def fig_counterfactual(cf):
    if not cf:
        return
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 7.8))
    groups = [
        (axes[0, 0], "d3_qrefiner", "d3 QCR residual scale s",
         [("d3_s0", 0.0), ("d3_s050", 0.5), ("d3_s1", 1.0)], "s"),
        (axes[0, 1], "d5_dpgs", "d5 DPGS tiny quota ratio r",
         [("d5_r0", 0.0), ("d5_r0125", 0.125), ("d5_r025", 0.25), ("d5_r050", 0.5)], "r"),
        (axes[1, 0], "d1_sch2", "d1_sch2 grid blend α (0=identity, 1=predicted)",
         [("d1_sch2_alpha0", 0.0), ("d1_sch2_alpha050", 0.5), ("d1_sch2_alpha1", 1.0)], "α"),
    ]
    for ax, model, title, arms, xlab in groups:
        xs, ap50, map5095, low = [], [], [], []
        for key, x in arms:
            if key not in cf:
                continue
            j = cf[key]
            xs.append(x)
            ap50.append(100 * j["overall"]["AP50"])
            map5095.append(100 * j["overall"]["mAP50_95"])
            low.append(100 * j["by_size"]["<8"]["mAP50"])
        if xs:
            ax.plot(xs, ap50, "-o", color="#0072B2", label="overall AP50")
            ax.plot(xs, map5095, "-s", color="#009E73", label="overall mAP50-95")
            ax.plot(xs, low, "-^", color="#D55E00", label="<8px AP50")
            for x, y in zip(xs, ap50):
                ax.text(x, y + 0.8, f"{y:.1f}", ha="center", fontsize=6.8, color="#0072B2")
        ax.set_xlabel(xlab, fontsize=8); ax.set_ylabel("AP / mAP %", fontsize=8)
        ax.set_title(title, fontsize=9, loc="left")
        ax.legend(fontsize=7, loc="best")
    ax = axes[1, 1]
    # bar comparisons for bypass / zero_f2 vs their official (value=1) behavior
    arms = [("d1_sch1", "official (value=1)", None),
            ("d1_sch1", "ResizerNet bypass", "d1_sch1_bypass"),
            ("d2_tinyformer", "official (value=1)", None),
            ("d2_tinyformer", "zero F2 input", "d2_zero_f2")]
    names, ap50, maps = [], [], []
    for model, name, key in arms:
        if key is None:
            p = Q / f"ap_ap_cls6_90ep_{model}_last_sixbins.json"
            j = load(p)
            names.append(f"{SHORT[model]} · {name}")
            ap50.append(100 * j["overall"]["AP50"])
            maps.append(100 * j["overall"]["mAP50_95"])
        elif key in cf:
            j = cf[key]
            names.append(f"{SHORT[model]} · {name}")
            ap50.append(100 * j["overall"]["AP50"])
            maps.append(100 * j["overall"]["mAP50_95"])
    if names:
        xs = np.arange(len(names))
        ax.bar(xs - 0.18, ap50, width=0.36, color="#0072B2", label="AP50")
        ax.bar(xs + 0.18, maps, width=0.36, color="#009E73", label="mAP50-95")
        ax.set_xticks(xs); ax.set_xticklabels(names, fontsize=6.6, rotation=18, ha="right")
        ax.set_ylabel("AP / mAP %", fontsize=8); ax.legend(fontsize=7)
        ax.set_title("同权重旁路/置零对照（last；官方参照 vs 反事实）", fontsize=9, loc="left")
    fig.suptitle("同权重反事实剂量–反应（全量 2,525 patches；官方 ProbIoU 口径；s=1/r=.25/α=1 与官方路径一致）", fontsize=10.5)
    fig.tight_layout()
    save(fig, "fig12_counterfactual_dose.png")


def main():
    summary = load(OUT / "aggregates/summary.json")
    boot = load(OUT / "aggregates/bootstrap.json")
    base = np.load(OUT / "gt_base.npz")
    apboot = load(OUT / "aggregates/ap_bootstrap.json") if (OUT / "aggregates/ap_bootstrap.json").exists() else None
    fig_overall_ap_ci(apboot)
    fig_size_ap_ci(apboot)
    fig_funnel(summary, base)
    fig_funnel_delta(boot)
    fig_mechanism_overview(summary, boot, base)
    fig_gt_outcomes(summary)
    fig_pred_errors(summary)
    fig_d3_refiner(summary)
    fig_sch2_mechanism(summary, base)
    fig_selection_levels(summary)
    p = OUT / "probes/d5_rescue.json"
    if p.exists():
        fig_d5_rescue(load(p))
    cf = {}
    for p in sorted((OUT / "cf").glob("cf_*.json")):
        # configs below use arm names without the leading "cf_" (e.g. d3_s0)
        cf[p.stem[len("cf_"):]] = load(p)
    fig_counterfactual(cf)
    print("FIGURES_DONE", flush=True)


if __name__ == "__main__":
    main()
