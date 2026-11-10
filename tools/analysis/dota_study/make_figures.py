"""Generate figures and galleries for the DOTA diagnostic evidence package."""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path("/mnt/d/cx/thired/deimv2_daod/out/dota_study")
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)
CLASSES = [
    "plane", "baseball-diamond", "bridge", "ground-track-field",
    "small-vehicle", "large-vehicle", "ship", "tennis-court",
    "basketball-court", "storage-tank", "soccer-ball-field", "roundabout",
    "harbor", "swimming-pool", "helicopter", "container-crane",
]
COLORS = ["#4c72b0", "#dd8452", "#55a868", "#c44e52", "#8172b3", "#937860"]


def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=150)
    plt.close(fig)
    print("wrote", FIG / name)


# ---------------------------------------------------------------- Layer A
la = load(OUT / "layerA/layerA_report.json")
items = sorted(la["classes"].items(), key=lambda kv: kv[1]["ap50"])
names = [c for c, _ in items]
ap50 = np.array([r["ap50"] * 100 for _, r in items])
ap75 = np.array([r["ap75"] * 100 for _, r in items])
x = np.arange(len(names))
fig, ax = plt.subplots(figsize=(13, 5.2))
ax.bar(x - 0.2, ap50, 0.4, label="AP50", color="#4c72b0")
ax.bar(x + 0.2, ap75, 0.4, label="AP75", color="#dd8452")
for i, (a, b) in enumerate(zip(ap50, ap75)):
    ax.text(i - 0.2, a + 0.8, f"{a:.1f}", ha="center", fontsize=6.5, rotation=90, va="bottom")
ax.set_xticks(x); ax.set_xticklabels(names, rotation=45, ha="right", fontsize=8)
ax.set_ylabel("AP (%)"); ax.set_title("Layer A: patch-level AP50 / AP75 by class (VOC07 11-pt)")
ax.legend(); ax.grid(axis="y", alpha=0.3)
save(fig, "fig_layerA_ap.png")

# ------------------------------------------------- encoder vs decoder coverage
cov = np.load(OUT / "probe_full/coverage.npz")
li = cov["layer_iou"]; short = cov["short"]; diff = cov["difficult"]; cls = cov["cls"]
mask = diff == 0
li, short, cls = li[mask], short[mask], cls[mask]
_enc_path = OUT / "encoder_topk_full_corrected.json"
if not _enc_path.exists():
    _enc_path = OUT / "encoder_topk_full.json"
enc = load(_enc_path)["summary"]
buckets = ["<16", "16-32", "32-96", ">=96"]
enc_vals, dec0, decf = [], [], []
for b in buckets:
    enc_vals.append(enc["by_size"][b]["cov50"] * 100)
    if b == "<16":
        m = short < 16
    elif b == "16-32":
        m = (short >= 16) & (short < 32)
    elif b == "32-96":
        m = (short >= 32) & (short < 96)
    else:
        m = short >= 96
    dec0.append(float((li[m, 0] >= 0.5).mean() * 100))
    decf.append(float((li[m, -1] >= 0.5).mean() * 100))
x = np.arange(len(buckets))
fig, ax = plt.subplots(figsize=(8.5, 4.8))
ax.bar(x - 0.25, enc_vals, 0.25, label="encoder top-k reference", color="#55a868")
ax.bar(x, dec0, 0.25, label="decoder layer 0", color="#dd8452")
ax.bar(x + 0.25, decf, 0.25, label="decoder final", color="#c44e52")
for i in range(len(buckets)):
    ax.text(i - 0.25, enc_vals[i] + 1, f"{enc_vals[i]:.1f}", ha="center", fontsize=8)
    ax.text(i, dec0[i] + 1, f"{dec0[i]:.1f}", ha="center", fontsize=8)
    ax.text(i + 0.25, decf[i] + 1, f"{decf[i]:.1f}", ha="center", fontsize=8)
ax.set_xticks(x); ax.set_xticklabels(buckets)
ax.set_ylabel("coverage@IoU0.5 (%)")
ax.set_title("Encoder reference coverage vs decoder query coverage by object size")
ax.set_ylim(0, 105); ax.legend(); ax.grid(axis="y", alpha=0.3)
save(fig, "fig_coverage_encoder_vs_decoder_size.png")

# class-level encoder vs decoder
enc_cls = enc["classes"]
by_cls = defaultdict(list)
for i, c in enumerate(cls):
    by_cls[c].append(li[i, -1] >= 0.5)
rows = []
for c in CLASSES:
    if c in enc_cls and c in by_cls:
        rows.append((c, enc_cls[c]["cov50"] * 100, float(np.mean(by_cls[c]) * 100), enc_cls[c]["n"]))
rows.sort(key=lambda r: r[1])
names = [r[0] for r in rows]
x = np.arange(len(rows))
fig, ax = plt.subplots(figsize=(13, 5.2))
ax.bar(x - 0.2, [r[1] for r in rows], 0.4, label="encoder top-k reference", color="#55a868")
ax.bar(x + 0.2, [r[2] for r in rows], 0.4, label="decoder final", color="#c44e52")
ax.set_xticks(x); ax.set_xticklabels(names, rotation=45, ha="right", fontsize=8)
ax.set_ylabel("coverage@IoU0.5 (%)")
ax.set_title("Coverage by class: encoder reference vs decoder final query")
ax.legend(); ax.grid(axis="y", alpha=0.3)
save(fig, "fig_coverage_encoder_vs_decoder_class.png")

# ------------------------------------------------------ per-layer curves
probe = load(OUT / "probe_full/eval_report.json")
L = probe["layers"]
layers = list(range(L))
map50 = [probe["layer_mAP50"][str(i)] * 100 for i in layers]
map75 = [probe["layer_mAP75"][str(i)] * 100 for i in layers]
cov50 = [float((li[:, i] >= 0.5).mean() * 100) for i in layers]
miou = [float(li[:, i].mean() * 100) for i in layers]
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
ax = axes[0]
ax.plot(layers, map50, "o-", label="mAP50", color="#4c72b0")
ax.plot(layers, map75, "s-", label="mAP75", color="#dd8452")
for i, (a, b) in enumerate(zip(map50, map75)):
    ax.text(i, a + 0.5, f"{a:.2f}", ha="center", fontsize=8)
ax.set_xlabel("decoder layer"); ax.set_ylabel("mAP (%)")
ax.set_title("Per-layer AP (patch-level)"); ax.legend(); ax.grid(alpha=0.3)
ax = axes[1]
ax.plot(layers, cov50, "o-", label="cov@IoU0.5", color="#55a868")
ax.plot(layers, miou, "s-", label="mean IoU x100", color="#8172b3")
for i, a in enumerate(cov50):
    ax.text(i, a - 1.5, f"{a:.1f}", ha="center", fontsize=8)
ax.set_xlabel("decoder layer"); ax.set_ylabel("%")
ax.set_title("Per-layer query coverage"); ax.legend(); ax.grid(alpha=0.3)
save(fig, "fig_layer_curves.png")

# ------------------------------------------------------- error taxonomy
tax = load(OUT / "error_taxonomy.json")
sel = ["small-vehicle", "container-crane", "bridge", "ship", "large-vehicle",
       "basketball-court", "swimming-pool", "plane"]
# overall weighted
def overall(li_):
    tps = ce = le = nc = n = 0
    for c in tax["classes"]:
        r = tax["classes"][c][str(li_)]
        n_c = r["n"]
        tps += r["tp"] * n_c; ce += r["class_err"] * n_c
        le += r["loc_err"] * n_c; nc += r["no_cand"] * n_c; n += n_c
    return np.array([tps, ce, le, nc]) / n * 100

fig, axes = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [1, 2]})
ax = axes[0]
ov0, ov5 = overall(0), overall(5)
x = np.arange(2)
bottom = np.zeros(2)
for idx, (label, color) in enumerate(zip(["TP", "class err", "loc err", "no candidate"],
                                          ["#55a868", "#8172b3", "#dd8452", "#c44e52"])):
    vals = np.array([ov0[idx], ov5[idx]])
    ax.bar(x, vals, bottom=bottom, label=label, color=color)
    for xi, (v, b) in enumerate(zip(vals, bottom)):
        if v > 3:
            ax.text(xi, b + v / 2, f"{v:.1f}", ha="center", va="center", color="white", fontsize=9)
    bottom += vals
ax.set_xticks(x); ax.set_xticklabels(["layer 0", "layer 5"])
ax.set_ylabel("% of GT"); ax.set_title("Error taxonomy (overall)"); ax.legend(fontsize=8)

ax = axes[1]
bottom = np.zeros(len(sel))
for idx, (label, color) in enumerate(zip(["TP", "class err", "loc err", "no candidate"],
                                          ["#55a868", "#8172b3", "#dd8452", "#c44e52"])):
    vals = np.array([tax["classes"][c]["5"][["tp", "class_err", "loc_err", "no_cand"][idx]] * 100 for c in sel])
    ax.bar(np.arange(len(sel)), vals, bottom=bottom, label=label, color=color)
    bottom += vals
ax.set_xticks(np.arange(len(sel))); ax.set_xticklabels(sel, rotation=45, ha="right", fontsize=8)
ax.set_ylabel("% of GT"); ax.set_title("Error taxonomy at final layer (selected classes)")
ax.legend(fontsize=8)
save(fig, "fig_error_taxonomy.png")

# ------------------------------------------------------- neck ablation
variants = [("base", "base"), ("zero_l0", "zero P3"), ("zero_l1", "zero P4"), ("zero_l2", "zero P5")]
neck_m50, neck_m75 = [], []
for v, _ in variants:
    d = load(OUT / f"neck_full/eval_{v}.json")
    neck_m50.append(np.mean([d["classes"][c]["ap50"] for c in d["classes"]]) * 100)
    neck_m75.append(np.mean([d["classes"][c]["ap75"] for c in d["classes"]]) * 100)
fig, ax = plt.subplots(figsize=(8, 4.5))
x = np.arange(len(variants)); w = 0.35
ax.bar(x - w / 2, neck_m50, w, label="mAP50", color="#4c72b0")
ax.bar(x + w / 2, neck_m75, w, label="mAP75", color="#dd8452")
for i, (a, b) in enumerate(zip(neck_m50, neck_m75)):
    ax.text(i - w / 2, a + 0.8, f"{a:.1f}", ha="center", fontsize=8)
    ax.text(i + w / 2, b + 0.8, f"{b:.1f}", ha="center", fontsize=8)
ax.set_xticks(x); ax.set_xticklabels([v[1] for v in variants])
ax.set_ylabel("mAP (%)"); ax.set_title("Neck level-zero ablation (patch-level)")
ax.legend(); ax.grid(axis="y", alpha=0.3)
save(fig, "fig_neck_ablation.png")

# ------------------------------------------------------- query budget
patch_ids = cov["patch"][mask]
dup = cov["dup50"][mask].astype(np.float32)
last_ok = (li[:, -1] >= 0.5)
per = defaultdict(lambda: {"q_large": 0.0, "small": [], "n_small": 0, "n_large": 0})
for i, p in enumerate(patch_ids):
    s = short[i]
    if s >= 32:
        per[p]["q_large"] += dup[i]; per[p]["n_large"] += 1
    elif s < 16:
        per[p]["small"].append(1.0 if last_ok[i] else 0.0); per[p]["n_small"] += 1
rows = [(r["q_large"], np.mean(r["small"])) for r in per.values() if r["n_small"] > 0]
fig, ax = plt.subplots(figsize=(8, 4.5))
xs = [r[0] for r in rows]; ys = [r[1] * 100 for r in rows]
ax.scatter(xs, ys, s=14, alpha=0.3, color="#4c72b0")
ax.set_xlabel("queries overlapping large objects (IoU>=0.5), per patch")
ax.set_ylabel("small-object coverage@0.5 (%)")
ax.set_title(f"Query-budget allocation vs small-object coverage (corr={np.corrcoef(xs, ys)[0,1]:.3f})")
ax.grid(alpha=0.3)
save(fig, "fig_query_budget.png")

# ------------------------------------------------------- cross attention
ca = load(OUT / "cross_attn_full.json")["summary"]["classes"]
sel2 = ["small-vehicle", "ship", "bridge", "plane", "storage-tank", "container-crane"]
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
for ax, li_ in zip(axes, (0, 5)):
    bottom = np.zeros(len(sel2))
    for lv in range(3):
        vals = np.array([ca[c][str(li_)]["mean_level_weights"][lv] * 100 for c in sel2])
        ax.bar(np.arange(len(sel2)), vals, bottom=bottom, label=f"P{3+lv}", color=COLORS[lv])
        bottom += vals
    ax.set_xticks(np.arange(len(sel2))); ax.set_xticklabels(sel2, rotation=45, ha="right", fontsize=8)
    ax.set_title(f"cross-attention level mass, layer {li_}")
    ax.set_ylabel("% of attention")
    ax.legend(fontsize=8)
save(fig, "fig_cross_attention.png")

# ------------------------------------------------------- threshold / NMS
tn = load(OUT / "layerC_threshold_nms.json")
configs = tn["configs"]
fig, ax = plt.subplots(figsize=(8, 4.5))
for nms in [None, 0.1, 0.3, 0.5]:
    rows = [c for c in configs if c["nms_thr"] == nms]
    rows.sort(key=lambda r: r["score_thr"])
    ax.plot([r["score_thr"] for r in rows], [r["mAP50"] * 100 for r in rows], "o-",
            label=f"NMS={nms}")
ax.set_xlabel("score threshold"); ax.set_ylabel("mAP50 (%)")
ax.set_title("Score threshold / NMS sweep (patch-level)")
ax.legend(); ax.grid(alpha=0.3)
save(fig, "fig_threshold_nms.png")

# ------------------------------------------------------- scale
scale_rows = [("1.0", OUT / "layerA/layerA_report.json", 64514)]
for v in ["0.5", "0.75", "1.25", "1.5"]:
    scale_rows.append((v, OUT / f"perturb_scale/eval_{v}.json", None))
labels, s50, s75, ns = [], [], [], []
for v, path, n in scale_rows:
    d = load(path)
    labels.append(v + "x")
    s50.append(np.mean([d["classes"][c]["ap50"] for c in d["classes"]]) * 100)
    s75.append(np.mean([d["classes"][c]["ap75"] for c in d["classes"]]) * 100)
    ns.append(n if n else sum(x["n_gt"] for x in d["classes"].values()))
fig, ax = plt.subplots(figsize=(8.5, 4.8))
x = np.arange(len(labels)); w = 0.35
ax.bar(x - w / 2, s50, w, label="mAP50", color="#4c72b0")
ax.bar(x + w / 2, s75, w, label="mAP75", color="#dd8452")
for i in range(len(labels)):
    ax.text(i - w / 2, s50[i] + 0.8, f"{s50[i]:.1f}", ha="center", fontsize=8)
    ax.text(i + w / 2, s75[i] + 0.8, f"{s75[i]:.1f}", ha="center", fontsize=8)
    ax.text(i, 2, f"n={ns[i]}", ha="center", fontsize=6.5, color="white")
ax.set_xticks(x); ax.set_xticklabels(labels)
ax.set_ylabel("mAP (%)"); ax.set_title("Apparent-scale perturbation (all patches; 1.0x = baseline)")
ax.legend(); ax.grid(axis="y", alpha=0.3)
save(fig, "fig_scale_perturb.png")

# ------------------------------------------------------- geometry
geo = [("base", OUT / "perturb_geo_subset/eval_base.json")]
for v in ["rot90", "rot180", "flip_h", "flip_v"]:
    geo.append((v, OUT / f"perturb_geo_subset/eval_{v}.json"))
g50, g75, glabels = [], [], []
for v, path in geo:
    d = load(path)
    glabels.append(v)
    g50.append(np.mean([d["classes"][c]["ap50"] for c in d["classes"]]) * 100)
    g75.append(np.mean([d["classes"][c]["ap75"] for c in d["classes"]]) * 100)
fig, ax = plt.subplots(figsize=(8.5, 4.6))
x = np.arange(len(glabels)); w = 0.35
ax.bar(x - w / 2, g50, w, label="mAP50", color="#4c72b0")
ax.bar(x + w / 2, g75, w, label="mAP75", color="#dd8452")
for i in range(len(glabels)):
    ax.text(i - w / 2, g50[i] + 0.6, f"{g50[i]:.1f}", ha="center", fontsize=8)
    ax.text(i + w / 2, g75[i] + 0.6, f"{g75[i]:.1f}", ha="center", fontsize=8)
ax.set_xticks(x); ax.set_xticklabels(glabels)
ax.set_ylabel("mAP (%)"); ax.set_title("Geometry perturbation (1200-patch subset)")
ax.legend(); ax.grid(axis="y", alpha=0.3)
save(fig, "fig_geo_perturb.png")

# ------------------------------------------------------- encoder levels
enc_cls = enc["classes"]
enc_sel = ["small-vehicle", "ship", "bridge", "container-crane", "plane", "storage-tank"]
fig, ax = plt.subplots(figsize=(9, 4.6))
bottom = np.zeros(len(enc_sel))
for lv in range(3):
    vals = np.array([enc_cls[c]["levels_mean"][lv] / 300 * 100 for c in enc_sel])
    ax.bar(np.arange(len(enc_sel)), vals, bottom=bottom, label=f"P{3+lv}", color=COLORS[lv])
    bottom += vals
ax.set_xticks(np.arange(len(enc_sel))); ax.set_xticklabels(enc_sel, rotation=30, ha="right", fontsize=9)
ax.set_ylabel("% of 300 selected tokens"); ax.set_title("Encoder top-k selected-token level distribution")
ax.legend(); ax.grid(axis="y", alpha=0.3)
save(fig, "fig_encoder_selected_levels.png")


# ------------------------------------------------------- galleries
def montage(files, title, out_name, cols=3, figsize=(15, 10)):
    rows = math.ceil(len(files) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=figsize)
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for ax, f in zip(axes, files):
        im = cv2.imread(str(f))
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        ax.imshow(im)
        ax.set_title(Path(f).stem.replace("__1__", " "), fontsize=8)
    fig.suptitle(title, fontsize=13)
    save(fig, out_name)


err_dir = OUT / "visuals_full/errors"
pick_err = [
    err_dir / "small-vehicle_FN_P2194__1__0___0.png",
    err_dir / "small-vehicle_TP_P2194__1__0___0.png",
    err_dir / "container-crane_TP_P2733__1__1648___1588.png",
    err_dir / "container-crane_FN_P2733__1__1648___1588.png",
    err_dir / "bridge_TP_P1269__1__824___1648.png",
    err_dir / "ship_TP_P0476__1__0___205.png",
    err_dir / "basketball-court_FN_P2587__1__1648___0.png",
    err_dir / "plane_TP_P1398__1__0___0.png",
    err_dir / "storage-tank_TP_P2695__1__824___824.png",
]
montage([p for p in pick_err if p.exists()], "Error panels: TP / FP / FN examples", "fig_gallery_errors.png")

ref_dir = OUT / "visuals_full/refine"
pick_ref = [
    ref_dir / "small-vehicle_P2194__1__0___0.png",
    ref_dir / "container-crane_P2733__1__1648___1588.png",
    ref_dir / "bridge_P1269__1__824___1648.png",
    ref_dir / "ship_P0476__1__0___205.png",
    ref_dir / "plane_P1398__1__0___0.png",
    ref_dir / "storage-tank_P2695__1__824___824.png",
]
montage([p for p in pick_ref if p.exists()], "Per-layer refinement overlays (L0-L5; colours = layers)", "fig_gallery_refine.png")

cam_dir = OUT / "visuals_full/gradcam"
pick_cam = [
    cam_dir / "small-vehicle_P0004__1__0___0_backbone_0.png",
    cam_dir / "small-vehicle_P0004__1__0___0_encoder_0.png",
    cam_dir / "container-crane_P2701__1__2926___1597_backbone_0.png",
    cam_dir / "plane_P0161__1__0___0_backbone_0.png",
    cam_dir / "ship_P0019__1__2472___2472_backbone_0.png",
    cam_dir / "bridge_P1225__1__0___2472_backbone_0.png",
]
montage([p for p in pick_cam if p.exists()], "Grad-CAM samples (backbone / encoder; GT green)", "fig_gallery_gradcam.png")

print("all figures done")
