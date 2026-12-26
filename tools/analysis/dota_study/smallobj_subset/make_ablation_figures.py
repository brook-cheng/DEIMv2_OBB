"""Generate visualizations for the 2026-12-26 completed-scheme six-bin AP ablation report.

Run inside WSL (deimv2 env) after JSONs are copied to out/dota_study/q_supplement.
Outputs PNGs to docs/engineering/assets/20261226_ablation_sixbins/.
"""
from pathlib import Path
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

REPO = Path("/mnt/d/cx/thired/deimv2_daod")
DATA = REPO / "out/dota_study/q_supplement"
OUTDIR = REPO / "docs/engineering/assets/20261226_ablation_sixbins"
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

# model order & colors (Okabe-Ito-ish, colour-blind safe)
MODELS = [
    ("baseline s_fz", "sfz", "#7F7F7F"),
    ("d1_sch1 (LtR)", "d1_sch1", "#0072B2"),
    ("d1_sch2 (LtD)", "d1_sch2", "#D55E00"),
    ("d2_tinyformer (PBM)", "d2_tinyformer", "#009E73"),
]
SHORT = {
    "sfz": "baseline s_fz",
    "d1_sch1": "d1_sch1 (LtR)",
    "d1_sch2": "d1_sch2 (LtD)",
    "d2_tinyformer": "d2_tinyformer (PBM)",
}
COLORS = {k: c for _, k, c in MODELS}
BINS = ["<8", "[8,12)", "[12,16)", "[16,24)", "[24,32)", ">=32"]
BIN_LABELS = ["<8px", "[8,12)", "[12,16)", "[16,24)", "[24,32)", ">=32px"]
METRIC_LABEL = {
    "AP50": "AP50", "AP75": "AP75", "mAP50_95": "mAP50-95",
    "mAP50": "AP50", "mAP75": "AP75",
}
METRIC_COLORS = {"AP50": "#4C78A8", "AP75": "#F58518", "mAP50_95": "#54A24B"}


def load(stem, best):
    fn = f"ap_cls6_{stem}{'_best2' if best else ''}_sixbins.json"
    return json.loads((DATA / fn).read_text(encoding="utf-8"))


def add_source(fig, text):
    fig.text(0.01, 0.01, text, ha="left", va="bottom", fontsize=7.5, color="#666666")


def save(fig, name):
    p = OUTDIR / name
    fig.savefig(p, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", p)


# ---------------------------------------------------------------- overall bars
def fig_overall(best, title, outname):
    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    metrics = [("AP50", "AP50"), ("AP75", "AP75"), ("mAP50_95", "mAP50-95")]
    x = np.arange(len(metrics))
    w = 0.19
    for i, (label, stem, color) in enumerate(MODELS):
        d = load(stem, best)
        vals = [d["overall"][m] * 100 for m, _ in metrics]
        pos = x + (i - 1.5) * w
        bars = ax.bar(pos, vals, width=w, color=color, label=label, edgecolor="white", linewidth=0.5)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.7, f"{v:.2f}", ha="center", va="bottom", fontsize=7.8)
    ax.set_xticks(x)
    ax.set_xticklabels([lab for _, lab in metrics])
    ax.set_ylabel("AP / mAP (%)")
    ax.set_ylim(0, max(50, max(load(s, best)["overall"]["AP50"] * 100 for _, s, _ in MODELS) + 8))
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.13), frameon=False, fontsize=9)
    add_source(fig, "overall = engine.eval.dota_eval (COCO-style 101-point AP, ProbIoU), small_cls6 val_1024 (2,525 patches)")
    save(fig, outname)


# ------------------------------------------------------------ delta horizontal
def fig_delta(best, base_best, title, outname):
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    metrics = [("AP50", "AP50"), ("AP75", "AP75"), ("mAP50_95", "mAP50-95")]
    base = load("sfz", base_best)["overall"]
    new_models = MODELS[1:]
    y = np.arange(len(new_models))
    h = 0.22
    for j, (m, lab) in enumerate(metrics):
        vals = [(load(s, best)["overall"][m] - base[m]) * 100 for _, s, _ in new_models]
        pos = y + (j - 1) * h
        bars = ax.barh(pos, vals, height=h, color=METRIC_COLORS[m], label=lab, edgecolor="white", linewidth=0.4)
        for b, v in zip(bars, vals):
            ax.text(v + (0.08 if v >= 0 else -0.08), b.get_y() + b.get_height() / 2, f"{v:+.2f}",
                    ha="left" if v >= 0 else "right", va="center", fontsize=8.2)
    ax.set_yticks(y)
    ax.set_yticklabels([SHORT[s] for _, s, _ in new_models])
    ax.axvline(0, color="black", lw=1.0)
    ax.set_xlabel("Δ vs baseline (percentage points, pp)")
    lim = max(2.5, max(abs(v) for m, _ in metrics for v in [(load(s, best)["overall"][m] - base[m]) * 100 for _, s, _ in new_models]) + 1.8)
    ax.set_xlim(-lim, lim)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend(loc="lower right", frameon=True, fontsize=8.5, ncol=3)
    add_source(fig, "Δ = model - baseline at same checkpoint rule (best_stg2 or last); positive = better")
    save(fig, outname)


# ------------------------------------------------------------------ six-bin
def fig_sixbin(best, metric, title, outname, extra_note=""):
    fig, ax = plt.subplots(figsize=(12.8, 5.0))
    x = np.arange(len(BINS))
    w = 0.19
    allv = []
    for i, (label, stem, color) in enumerate(MODELS):
        d = load(stem, best)
        vals = [d["by_size"][b][metric] * 100 for b in BINS]
        allv += vals
        pos = x + (i - 1.5) * w
        bars = ax.bar(pos, vals, width=w, color=color, label=label, edgecolor="white", linewidth=0.4)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.1f}", ha="center", va="bottom", fontsize=6.9)
    ax.set_xticks(x)
    ax.set_xticklabels(BIN_LABELS)
    ax.set_xlabel("GT short-side bin (px)")
    ax.set_ylabel(f"{METRIC_LABEL.get(metric, metric)} (%)")
    ax.set_ylim(0, max(allv) + 10)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.13), frameon=False, fontsize=9)
    add_source(fig, "six-bin = engine.eval.obb_eval.ap_per_class + out-of-range GT ignore; different implementation from overall "
                   + extra_note)
    save(fig, outname)


# ---------------------------------------------------------------- per-class
def fig_perclass(best, title, outname):
    fig, ax = plt.subplots(figsize=(11.5, 6.2))
    d0 = load("sfz", best)
    classes = list(d0["overall"]["per_class"].keys())
    y = np.arange(len(classes))[::-1]  # bridge at top
    h = 0.19
    maxv = 0
    for i, (label, stem, color) in enumerate(MODELS):
        d = load(stem, best)
        vals = [d["overall"]["per_class"][c]["AP50"] * 100 for c in classes]
        maxv = max(maxv, max(vals))
        pos = y + (i - 1.5) * h
        bars = ax.barh(pos, vals, height=h, color=color, label=label, edgecolor="white", linewidth=0.4)
        for b, v in zip(bars, vals):
            ax.text(v + 0.8, b.get_y() + b.get_height() / 2, f"{v:.1f}", va="center", ha="left", fontsize=7.4)
    ax.set_yticks(y)
    ax.set_yticklabels(classes)
    ax.set_xlim(0, maxv + 12)
    ax.set_xlabel("Per-class AP50 (%) — overall evaluation")
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.1), frameon=False, fontsize=9)
    add_source(fig, "per-class AP50 from overall dict (all boxes, dota_eval); small_cls6 val_1024 (2,525 patches)")
    save(fig, outname)


# ----------------------------------------------------- best vs last checkpoints
def fig_best_vs_last(title, outname):
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    for ax, metric, mlab in zip(axes, ["AP50", "mAP50_95"], ["AP50", "mAP50-95"]):
        x = np.arange(len(MODELS))
        w = 0.35
        vbest = [load(s, True)["overall"][metric] * 100 for _, s, _ in MODELS]
        vlast = [load(s, False)["overall"][metric] * 100 for _, s, _ in MODELS]
        b1 = ax.bar(x - w / 2, vbest, w, color="#4C78A8", label="best_stg2")
        b2 = ax.bar(x + w / 2, vlast, w, color="#F58518", label="last (ep49)")
        for bars in (b1, b2):
            for b in bars:
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.5, f"{b.get_height():.2f}",
                        ha="center", va="bottom", fontsize=7.8)
        ax.set_xticks(x)
        ax.set_xticklabels([SHORT[s].replace(" (", "\n(") for _, s, _ in MODELS], fontsize=8.2)
        ax.set_ylabel(f"{mlab} (%)")
        ax.set_ylim(0, max(vbest + vlast) + 12)
        ax.set_title(mlab, fontsize=11)
    axes[1].legend(loc="upper right", frameon=False, fontsize=8.5)
    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0.03, 1, 0.95])
    add_source(fig, "highlight: d1_sch2 best_stg2 (ep34) vs last (ep49) — internal-val mAP best is not six-bin overall best")
    save(fig, outname)


if __name__ == "__main__":
    fig_overall(True, "Overall metrics — best_stg2 (COCO-style AP, %)", "abl_01_overall_best2.png")
    fig_delta(True, True, "Δ vs baseline best_stg2 (overall, pp)", "abl_02_delta_overall_best2_vs_base.png")
    fig_overall(False, "Overall metrics — last (epoch 49, %)", "abl_03_overall_last.png")
    fig_delta(False, False, "Δ vs baseline last ep49 (overall, pp)", "abl_04_delta_overall_last_vs_base.png")
    fig_sixbin(True, "mAP50", "Six-bin AP50 — best_stg2 (%)", "abl_05_sixbin_ap50_best2.png")
    fig_sixbin(True, "mAP75", "Six-bin AP75 — best_stg2 (%)", "abl_06_sixbin_ap75_best2.png")
    fig_sixbin(True, "mAP50_95", "Six-bin mAP50-95 — best_stg2 (%)", "abl_07_sixbin_map50_95_best2.png")
    fig_sixbin(False, "mAP50", "Six-bin AP50 — last ep49 (%)", "abl_08_sixbin_ap50_last.png")
    fig_sixbin(False, "mAP50_95", "Six-bin mAP50-95 — last ep49 (%)", "abl_09_sixbin_map50_95_last.png")
    fig_perclass(True, "Per-class overall AP50 — best_stg2 (%)", "abl_10_perclass_ap50_best2.png")
    fig_best_vs_last("Checkpoint rule matters: best_stg2 vs last (overall, %)", "abl_11_best_vs_last_overall.png")
    print("ALL_FIGURES_DONE")
