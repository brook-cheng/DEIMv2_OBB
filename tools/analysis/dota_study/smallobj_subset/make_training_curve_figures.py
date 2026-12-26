"""Plot training curves from per-epoch log.txt (no Comet). Run in WSL deimv2 env."""
from pathlib import Path
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path("/mnt/d/cx/thired/deimv2_daod")
BASE = REPO / "out/dota_study/ablation_logs"
OUT = REPO / "docs/engineering/assets/20261226_training_curves"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["WenQuanYi Zen Hei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False
plt.rcParams["axes.grid"] = True
plt.rcParams["axes.axisbelow"] = True
plt.rcParams["grid.alpha"] = 0.25
plt.rcParams["grid.linestyle"] = "--"
plt.rcParams["savefig.dpi"] = 160

RUNS = [
    ("baseline s_fz", "dota15_cls6_s_fz", "#7F7F7F"),
    ("d1_sch1 (LtR)", "dota15_cls6_s_fz_d1_sch1", "#0072B2"),
    ("d1_sch2 (LtD)", "dota15_cls6_s_fz_d1_sch2", "#D55E00"),
    ("d2_tinyformer (PBM)", "dota15_cls6_s_fz_d2_tinyformer", "#009E73"),
]
ONGOING = [
    ("d2_redhf (running, half-val 1263 imgs)", "dota15_cls6_s_fz_d2_redhf", "#9467BD"),
    ("d3_qrefiner (running)", "dota15_cls6_s_fz_d3_qrefiner", "#8C564B"),
]


def load(name):
    rows = [json.loads(l) for l in (BASE / name / "log.txt").read_text(errors="ignore").splitlines() if l.strip().startswith("{")]
    ep = np.array([r["epoch"] for r in rows], dtype=float)
    def arr(k, mult=100.0):
        return np.array([r.get(k, np.nan) for r in rows], dtype=float) * mult
    return {
        "ep": ep,
        "AP50": arr("test_AP50"), "AP75": arr("test_AP75"), "mAP": arr("test_mAP50_95"),
        "P": arr("test_precision"), "R": arr("test_recall"), "F1": arr("test_f1"),
        "loss": np.array([r.get("train_loss", np.nan) for r in rows], dtype=float),
        "lr": np.array([r.get("train_lr", np.nan) for r in rows], dtype=float),
        "seen": rows[-1].get("test_seen"),
    }


def add_source(fig, text):
    fig.text(0.01, 0.01, text, ha="left", va="bottom", fontsize=7.5, color="#666666")


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT / name)


# ---------------- 1. validation metrics: AP50 / AP75 / mAP50-95 ----------------
def fig_val():
    data = {n: load(n) for _, n, _ in RUNS}
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9))
    for ax, key, title in zip(axes, ["AP50", "AP75", "mAP"], ["AP50 (val, %)", "AP75 (val, %)", "mAP50-95 (val, %)"]):
        for label, name, color in RUNS:
            d = data[name]
            i = int(np.argmax(d[key]))
            ax.plot(d["ep"], d[key], color=color, lw=1.5, alpha=0.95,
                    label=f"{label}: best {d[key][i]:.2f} @ep{int(d['ep'][i])}")
            ax.scatter([d["ep"][i]], [d[key][i]], marker="*", s=120, color=color, edgecolor="white", linewidth=0.6, zorder=5)
        ax.set_xlim(0, 49); ax.set_xlabel("epoch"); ax.set_ylabel(title); ax.set_title(title, fontsize=11)
        ax.legend(loc="lower right", fontsize=7.4, frameon=True, framealpha=0.9)
    fig.suptitle("训练内 val 曲线（每 epoch；★ = 该指标最佳点）", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0.04, 1, 0.94])
    add_source(fig, "source: outputs/<run>/log.txt (test_AP50/test_AP75/test_mAP50_95); 168; single seed; 2524 val images")
    save(fig, "tc_01_val_ap_curves.png")


# ---------------- 2. precision / recall / f1 --------------------------------
def fig_prf():
    data = {n: load(n) for _, n, _ in RUNS}
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.6))
    for ax, key, title in zip(axes, ["P", "R", "F1"], ["Precision (max-F1, %)", "Recall (max-F1, %)", "F1 (%)"]):
        for label, name, color in RUNS:
            d = data[name]
            ax.plot(d["ep"], d[key], color=color, lw=1.4, alpha=0.95, label=label)
        ax.set_xlim(0, 49); ax.set_xlabel("epoch"); ax.set_ylabel(title); ax.set_title(title, fontsize=11)
    axes[0].legend(loc="lower right", fontsize=8.5, frameon=True)
    fig.suptitle("训练内 val 的 precision / recall / F1 曲线（每 epoch）", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0.04, 1, 0.94])
    add_source(fig, "source: outputs/<run>/log.txt (test_precision/test_recall/test_f1); 168; single seed")
    save(fig, "tc_02_val_prf_curves.png")


# ---------------- 3. train loss and lr --------------------------------------
def fig_loss_lr():
    fig, axes = plt.subplots(2, 1, figsize=(12.5, 7.6), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0]})
    ax = axes[0]
    for label, name, color in RUNS:
        d = load(name)
        ax.plot(d["ep"], d["loss"], color=color, alpha=0.28, lw=0.9)
        if len(d["loss"]) >= 5:
            sm = np.convolve(d["loss"], np.ones(5) / 5, mode="valid")
            ax.plot(d["ep"][4:], sm, color=color, lw=2.0, label=label)
    ax.set_ylabel("train loss (total)")
    ax.set_title("训练总 loss（淡线=原值，粗线=5-epoch 滑动平均）", fontsize=11)
    ax.legend(loc="upper right", fontsize=8.5, ncol=2, frameon=False)
    ax2 = axes[1]
    d0 = load(RUNS[0][1])
    ax2.plot(d0["ep"], d0["lr"], color="black", lw=1.8)
    ax2.set_ylabel("train_lr (backbone group)")
    ax2.set_xlabel("epoch")
    ax2.set_title("学习率曲线（FlatCosine: warmup 5, flat 25, cosine 25→40, 最后 10 epoch 固定 min_lr=0.5×peak）", fontsize=10)
    ax2.axvspan(40, 49, color="#F4A261", alpha=0.18)
    ax2.text(44.5, ax2.get_ylim()[1] * 0.55, "LR = 5e-6\n50% of peak", ha="center", fontsize=8.5, color="#8a4b08")
    fig.suptitle("训练曲线：total loss 与学习率（4 个已完成 run，同 LR 调度）", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0.04, 1, 0.95])
    add_source(fig, "source: outputs/<run>/log.txt train_loss/train_lr. 总 loss 的组成因方案而异（如 d1 含 density 项），仅看趋势，不用于方案优劣比较。")
    save(fig, "tc_03_train_loss_and_lr.png")


# ---------------- 4. per-run smoothed convergence panels --------------------
def fig_convergence():
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 8.0))
    for ax, (label, name, color) in zip(axes.ravel(), RUNS):
        d = load(name)
        ep = d["ep"]; m = d["mAP"]
        ax.plot(ep, m, color=color, lw=1.0, alpha=0.35, marker="o", ms=2.5)
        sm = np.convolve(m, np.ones(5) / 5, mode="valid")
        ax.plot(ep[4:], sm, color=color, lw=2.2, label="5-ep trailing mean")
        i = int(np.argmax(m)); ax.scatter([ep[i]], [m[i]], marker="*", s=160, color=color, edgecolor="white", linewidth=0.7, zorder=5)
        ax.axhline(m[i], color=color, ls=":", lw=1.0, alpha=0.7)
        slope10 = np.polyfit(np.arange(10), m[-10:], 1)[0]
        std10 = m[-10:].std(); rng10 = m[-10:].max() - m[-10:].min()
        text = (f"best ep{int(ep[i])}: mAP {m[i]:.2f}%\nlast ep{int(ep[-1])}: {m[-1]:.2f}%\n"
                f"last-10 OLS slope {slope10:+.3f} pp/ep\nlast-10 std {std10:.2f} pp, range {rng10:.2f} pp")
        ax.text(0.02, 0.97, text, transform=ax.transAxes, ha="left", va="top", fontsize=8.4,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#cccccc", alpha=0.9))
        ax.set_title(label, fontsize=11, fontweight="bold")
        ax.set_xlabel("epoch"); ax.set_ylabel("mAP50-95 (val, %)")
        ax.legend(loc="lower right", fontsize=7.5, frameon=False)
    fig.suptitle("收敛形态：训练内 val mAP50-95（★=最佳点，虚线=最佳值）", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0.04, 1, 0.96])
    add_source(fig, "source: log.txt test_mAP50_95; 4 completed runs, 50 epochs, single seed; last-10 slope in percentage-points/epoch.")
    save(fig, "tc_04_convergence_panels.png")


# ---------------- 5. ongoing runs -------------------------------------------
def fig_ongoing():
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.5))
    for ax, (label, name, color) in zip(axes, ONGOING):
        d = load(name)
        ax.plot(d["ep"], d["mAP"], color=color, lw=1.6, label="mAP50-95")
        ax.plot(d["ep"], d["AP50"], color=color, lw=1.1, ls="--", alpha=0.7, label="AP50")
        ax.set_title(f"{label}  (test_seen={d['seen']})", fontsize=10.5)
        ax.set_xlabel("epoch"); ax.set_ylabel("val (%)")
        ax.legend(loc="lower right", fontsize=8, frameon=False)
        ax.set_xlim(min(d["ep"]), max(d["ep"]))
    fig.suptitle("进行中 run 的训练内 val 曲线（部分 epoch）", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0.04, 1, 0.94])
    add_source(fig, "d2_redhf: DDP rank 的 val seen=1263（半验证集），mAP 绝对值不可与单卡 2524 直接比较；d3_qrefiner: 2524。两 run 在采样时仍在训练。")
    save(fig, "tc_05_ongoing_runs_partial.png")


if __name__ == "__main__":
    fig_val()
    fig_prf()
    fig_loss_lr()
    fig_convergence()
    fig_ongoing()
    print("ALL_TRAINING_CURVE_FIGURES_DONE")
