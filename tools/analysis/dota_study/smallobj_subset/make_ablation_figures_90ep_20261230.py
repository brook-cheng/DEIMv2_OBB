"""Figures for the 90-epoch six-bin AP ablation including the YOLO11x-OBB teacher.

Input: out/dota_study/90ep_eval/ablation90_summary.json
Output: docs/engineering/assets/20261230_ablation_90ep_yolo/*.png
Run inside WSL (deimv2 env).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[4]
SUMMARY = REPO / "out/dota_study/90ep_eval/ablation90_summary.json"
OUTDIR = REPO / "docs/engineering/assets/20261230_ablation_90ep_yolo"
OUTDIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["WenQuanYi Zen Hei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 110
plt.rcParams["savefig.dpi"] = 170
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False
plt.rcParams["axes.grid"] = True
plt.rcParams["axes.axisbelow"] = True
plt.rcParams["grid.alpha"] = 0.25
plt.rcParams["grid.linestyle"] = "--"

# key -> (short label, colour)
MODELS = [
    ("sfz", "baseline s_fz", "#7F7F7F"),
    ("d1_sch1", "d1_sch1 LtR", "#0072B2"),
    ("d1_sch2", "d1_sch2 LtD", "#D55E00"),
    ("d2_tinyformer", "d2_tinyformer PBM", "#009E73"),
    ("d3_qrefiner", "d3_qrefiner QCR", "#CC79A7"),
    ("d5_dpgs", "d5_dpgs DPGS", "#E69F00"),
    ("yolo11x_obb", "YOLO11x-OBB teacher", "#111111"),
]
KEYS = [k for k, _, _ in MODELS]
SHORT = {k: lab for k, lab, _ in MODELS}
COLORS = {k: c for k, _, c in MODELS}
BINS = ["<8", "[8,12)", "[12,16)", "[16,24)", "[24,32)", ">=32"]
BIN_LABELS = ["<8px", "[8,12)", "[12,16)", "[16,24)", "[24,32)", ">=32px"]
CLASS_ORDER = ["bridge", "small-vehicle", "large-vehicle", "ship", "helicopter", "container-crane"]
DPI_NOTE = "small_cls6 val_1024 (2,525 patches); overall = engine.eval.dota_eval COCO-101 AP (ProbIoU); six-bin = engine.eval.obb_eval + out-of-range GT ignore"


def load():
    return json.loads(SUMMARY.read_text(encoding="utf-8"))


def save(fig, name):
    p = OUTDIR / name
    fig.savefig(p, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", p)


def fig_overall(summary, rule, title, outname):
    d = summary[rule]
    keys = [k for k in KEYS if k in d]
    metrics = [("AP50", "AP50"), ("AP75", "AP75"), ("mAP50_95", "mAP50-95")]
    fig, ax = plt.subplots(figsize=(12.6, 5.2))
    x = np.arange(len(metrics))
    n = len(keys)
    w = 0.8 / n
    for i, k in enumerate(keys):
        vals = [d[k]["overall"][m] * 100 for m, _ in metrics]
        pos = x + (i - (n - 1) / 2) * w
        bars = ax.bar(pos, vals, w, color=COLORS[k], label=SHORT[k], edgecolor="white", linewidth=0.4)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.2f}", ha="center", va="bottom",
                    fontsize=6.3, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels([lab for _, lab in metrics])
    ax.set_ylabel("AP / mAP (%)")
    top = max(d[k]["overall"]["AP50"] * 100 for k in keys)
    ax.set_ylim(0, top + 12)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.14), frameon=False, fontsize=8.2)
    fig.text(0.01, 0.01, DPI_NOTE, ha="left", va="bottom", fontsize=6.8, color="#666666")
    save(fig, outname)


def fig_delta_overall(summary, rule, base_key, title, outname):
    d = summary[rule]
    base = d[base_key]["overall"]
    keys = [k for k in KEYS if k in d and k != base_key]
    metrics = [("AP50", "AP50", "#4C78A8"), ("AP75", "AP75", "#F58518"), ("mAP50_95", "mAP50-95", "#54A24B")]
    fig, ax = plt.subplots(figsize=(11.2, 4.8))
    y = np.arange(len(keys))
    h = 0.24
    for j, (m, lab, color) in enumerate(metrics):
        vals = [(d[k]["overall"][m] - base[m]) * 100 for k in keys]
        pos = y + (j - 1) * h
        bars = ax.barh(pos, vals, h, color=color, label=lab, edgecolor="white", linewidth=0.4)
        for b, v in zip(bars, vals):
            ax.text(v + (0.1 if v >= 0 else -0.1), b.get_y() + b.get_height() / 2, f"{v:+.2f}",
                    ha="left" if v >= 0 else "right", va="center", fontsize=8.0)
    ax.set_yticks(y)
    ax.set_yticklabels([SHORT[k] for k in keys])
    ax.invert_yaxis()
    ax.axvline(0, color="black", lw=1.0)
    ax.set_xlabel("Delta vs baseline s_fz (percentage points, pp) - positive is better")
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend(loc="lower right", frameon=True, fontsize=8.2, ncol=3)
    lim = max(2.5, max(abs((d[k]["overall"][m] - base[m]) * 100) for k in keys for m, _, _ in metrics) + 1.8)
    ax.set_xlim(-lim, lim)
    save(fig, outname)


def fig_sixbin(summary, rule, metric, title, outname, delta_base=None):
    d = summary[rule]
    keys = [k for k in KEYS if k in d]
    fig, ax = plt.subplots(figsize=(11.2, 5.2))
    x = np.arange(len(BINS))
    for k in keys:
        vals = [d[k]["by_size"][b][metric] * 100 for b in BINS]
        if delta_base is not None:
            base = d[delta_base]["by_size"]
            vals = [v - base[b][metric] * 100 for b, v in zip(BINS, vals)]
        ax.plot(x, vals, "-o", color=COLORS[k], lw=1.9, ms=4.5,
                label=SHORT[k], ls="--" if k == delta_base else "-", alpha=0.9)
    if delta_base is not None:
        ax.axhline(0, color="black", lw=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(BIN_LABELS)
    ax.set_xlabel("GT short-side bin (px)")
    ax.set_ylabel(("Delta vs baseline (pp)" if delta_base is not None else f"{metric} (%)"))
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.14), frameon=False, fontsize=8.2)
    ax.margins(y=0.14)
    if delta_base is not None:
        ax.set_ylim(-11, 11)
    fig.text(0.01, 0.01, DPI_NOTE, ha="left", va="bottom", fontsize=6.8, color="#666666")
    save(fig, outname)


def fig_best_vs_last(summary, title, outname):
    keys = [k for k in KEYS if k in summary["best2"] and k in summary["last"]]
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.8))
    for ax, metric, mlab in zip(axes, ["AP50", "mAP50_95"], ["AP50", "mAP50-95"]):
        x = np.arange(len(keys))
        vb = [summary["best2"][k]["overall"][metric] * 100 for k in keys]
        vl = [summary["last"][k]["overall"][metric] * 100 for k in keys]
        for i, k in enumerate(keys):
            ax.plot([i, i], [vb[i], vl[i]], color="#999999", lw=1.2, zorder=1)
        ax.scatter(x, vb, s=58, color="#4C78A8", label="best checkpoint", zorder=3)
        ax.scatter(x, vl, s=58, color="#F58518", marker="s", label="last checkpoint", zorder=3)
        for i in x:
            ax.text(i, vb[i] + 0.55, f"{vb[i]:.1f}", ha="center", va="bottom", fontsize=7.2, color="#2E5F8A")
            ax.text(i, vl[i] - 0.8, f"{vl[i]:.1f}", ha="center", va="top", fontsize=7.2, color="#9C540C")
        ax.set_xticks(x)
        ax.set_xticklabels([SHORT[k].replace(" (", "\n(") for k in keys], fontsize=7.4, rotation=18, ha="right")
        ax.set_ylabel(f"{mlab} (%)")
        ax.set_title(mlab, fontsize=11)
        ax.margins(y=0.2)
    axes[0].legend(loc="upper right", frameon=False, fontsize=8.5)
    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0.03, 1, 0.95])
    fig.text(0.01, 0.01, "best = best_stg2 for DEIM (internal-val mAP) / best.pt for YOLO; last = final epoch (DEIM ep89, YOLO ep100)", ha="left", va="bottom", fontsize=6.8, color="#666666")
    save(fig, outname)


def fig_perclass(summary, rule, title, outname):
    d = summary[rule]
    keys = [k for k in KEYS if k in d]
    classes = [c for c in CLASS_ORDER if c in d[keys[0]]["per_class_AP50"]]
    fig, ax = plt.subplots(figsize=(12.8, 6.4))
    y = np.arange(len(classes))[::-1]
    n = len(keys)
    h = 0.8 / n
    for i, k in enumerate(keys):
        vals = [d[k]["per_class_AP50"][c] * 100 for c in classes]
        pos = y + (i - (n - 1) / 2) * h
        bars = ax.barh(pos, vals, h, color=COLORS[k], label=SHORT[k], edgecolor="white", linewidth=0.4)
        for b, v in zip(bars, vals):
            ax.text(v + 0.6, b.get_y() + b.get_height() / 2, f"{v:.1f}", va="center", ha="left", fontsize=6.5)
    ax.set_yticks(y)
    ax.set_yticklabels(classes)
    ax.set_xlabel("Per-class AP50 (%) - overall evaluation")
    ax.set_xlim(0, max(d[k]["per_class_AP50"][c] * 100 for k in keys for c in classes) + 11)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.12), frameon=False, fontsize=8.2)
    fig.text(0.01, 0.01, DPI_NOTE, ha="left", va="bottom", fontsize=6.8, color="#666666")
    save(fig, outname)


if __name__ == "__main__":
    s = load()
    missing = {}
    for rule in ("best2", "last"):
        missing[rule] = [k for k in KEYS if k not in s.get(rule, {})]
        print(rule, "missing:", missing[rule])
    fig_overall(s, "best2", "Overall metrics - best checkpoints (90 epochs; DEIM + YOLO11x-OBB)", "abl90_01_overall_best.png")
    fig_delta_overall(s, "best2", "sfz", "Overall delta vs baseline s_fz - best checkpoints (pp)", "abl90_02_delta_overall_best_vs_sfz.png")
    fig_overall(s, "last", "Overall metrics - last checkpoints (DEIM ep89 / YOLO ep100)", "abl90_03_overall_last.png")
    fig_delta_overall(s, "last", "sfz", "Overall delta vs baseline s_fz - last checkpoints (pp)", "abl90_04_delta_overall_last_vs_sfz.png")
    fig_sixbin(s, "best2", "mAP50", "Six-bin AP50 - best checkpoints", "abl90_05_sixbin_ap50_best.png")
    fig_sixbin(s, "best2", "mAP50_95", "Six-bin mAP50-95 - best checkpoints", "abl90_06_sixbin_map50_95_best.png")
    fig_sixbin(s, "best2", "mAP50", "Six-bin AP50 delta vs baseline - best checkpoints", "abl90_07_sixbin_ap50_delta_best.png", delta_base="sfz")
    fig_sixbin(s, "best2", "mAP50_95", "Six-bin mAP50-95 delta vs baseline - best checkpoints", "abl90_08_sixbin_map50_95_delta_best.png", delta_base="sfz")
    fig_best_vs_last(s, "Best vs last checkpoint - overall metrics (90-epoch ablations)", "abl90_09_best_vs_last_overall.png")
    fig_perclass(s, "best2", "Per-class AP50 - best checkpoints", "abl90_10_perclass_ap50_best.png")
    print("ALL_FIGURES_DONE")
