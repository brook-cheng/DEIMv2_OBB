"""Q1: token budget / hit-rate by size (plan Q1 steps A, B, C; CPU only).

Frozen protocol (frozen_q_supplement.json):
  size bins by GT short side px on the 1024 canvas: <8, [8,12), [12,16),
  [16,24), [24,32), >=32; token grid = 1024/16 = 64x64 with patch size 16
  (ViT-S/16plus), token centers at (16i+8, 16j+8).

Step A (token arithmetic, unconditional GT universe = difficult==0 parsed from
  val_1024 labelTxt):
    * area_equiv_tokens = quad_area / 16^2
    * bbox_ceil_tokens  = ceil(w_bbox/16) * ceil(h_bbox/16)   (conservative upper bound)
    * n_centers_inside  = number of token centers strictly inside the GT quad
    * hit_rate          = fraction of GT with n_centers_inside >= 1
  Step B (attention mass inside GT, existing val NPZ, pre-covered rows):
    * mass_inside = sum(w * inside) / sum(w) with s_loc (normalized absolute
      coords, meta attn_geometry: 8 heads, points [3,6,3]) and per-head softmax w;
    * median + cluster-bootstrap CI (original image id) by size bin.
  Step C (hit/coverage curves by the same bins, each source binned by its own
      `short` field, universe kept consistent):
    * encoder top-k reference coverage  (out/dota_study/encoder_topk_full_corrected.json)
    * decoder layer 0 / final coverage  (out/dota_study/probe_full/coverage.npz, difficult==0)
    * pre-covered rate and L0 lost rate (l0_vis val NPZ, encoder-covered universe)
  Cross-check: legacy 4-bucket numbers must reproduce the docs (82.9/89.2/93.0/96.3
  encoder; 46.9/48.0 decoder L0/final) before the 6-bin report is trusted.

Outputs: out/dota_study/q_supplement/q1_token_by_size.json
         out/dota_study/q_supplement/q1_attention_by_size.json
         out/dota_study/q_supplement/q1_hitrate_curves.png
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path("/mnt/d/cx/thired/deimv2_daod")
sys.path.insert(0, str(REPO / "tools/analysis/dota_study/l0_vis"))
from common import orig_ids, point_in_quad  # noqa: E402

VAL_GT = Path("/mnt/d/project_data/public/DOTA-V1.5/split/val_1024/labelTxt")
VAL_NPZ = REPO / "out/dota_study/l0_vis/l0_vis_val_full.npz"
ENC_JSON = REPO / "out/dota_study/encoder_topk_full_corrected.json"
COV_NPZ = REPO / "out/dota_study/probe_full/coverage.npz"
OUT = REPO / "out/dota_study/q_supplement"

PATCH = 16
IMG = 1024
NGRID = IMG // PATCH                       # 64
CENTERS = (np.arange(NGRID) + 0.5) * PATCH  # token centers, px
SIZE_EDGES = [0.0, 8.0, 12.0, 16.0, 24.0, 32.0, np.inf]
LEGACY = [(0.0, 16.0), (16.0, 32.0), (32.0, 96.0), (96.0, np.inf)]
BOOT, SEED, CI = 2000, 20261119, 0.95


def save_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=float),
                    encoding="utf-8")


def bin_idx(v: np.ndarray, edges) -> np.ndarray:
    return np.clip(np.searchsorted(edges, v, side="right") - 1, 0, len(edges) - 2)


def bin_labels(edges, suffix: str = "") -> list[str]:
    out = []
    for i in range(len(edges) - 1):
        a, b = float(edges[i]), float(edges[i + 1])
        if a == 0.0:
            out.append(f"<{b:g}{suffix}")
        elif math.isinf(b):
            out.append(f">={a:g}{suffix}")
        else:
            out.append(f"[{a:g},{b:g}){suffix}")
    return out


def cluster_bootstrap_median(x: np.ndarray, groups, n_iter=BOOT, seed=SEED, ci=CI):
    ug = np.unique(groups)
    if len(ug) < 2:
        m = float(np.median(x))
        return m, m
    idx_by = {g: np.where(groups == g)[0] for g in ug}
    rng = np.random.default_rng(seed)
    meds = np.empty(n_iter)
    for it in range(n_iter):
        pick = rng.choice(ug, size=len(ug), replace=True)
        sel = np.concatenate([idx_by[g] for g in pick])
        meds[it] = np.median(x[sel])
    lo, hi = np.percentile(meds, [(1 - ci) / 2 * 100, (1 + ci) / 2 * 100])
    return float(lo), float(hi)


def cluster_bootstrap_rate(x: np.ndarray, groups, n_iter=BOOT, seed=SEED, ci=CI):
    """Bootstrap CI of a mean rate (0/1 array), resampling original images."""
    ug = np.unique(groups)
    if len(ug) < 2:
        m = float(x.mean())
        return m, m
    idx_by = {g: np.where(groups == g)[0] for g in ug}
    rng = np.random.default_rng(seed)
    vals = np.empty(n_iter)
    for it in range(n_iter):
        pick = rng.choice(ug, size=len(ug), replace=True)
        sel = np.concatenate([idx_by[g] for g in pick])
        vals[it] = x[sel].mean()
    lo, hi = np.percentile(vals, [(1 - ci) / 2 * 100, (1 + ci) / 2 * 100])
    return float(lo), float(hi)


# ---------------------------------------------------------------------------
# Step A: parse GT quads and token arithmetic
# ---------------------------------------------------------------------------
def parse_label_txt(root: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Parse val_1024 labelTxt -> quads (N,4,2 px), short side, difficult, patch names."""
    quads, shorts, diffs, patches = [], [], [], []
    for p in sorted(root.glob("*.txt")):
        for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            t = line.split()
            if len(t) < 10 or not t[0].lstrip("-").replace(".", "", 1).isdigit():
                continue  # skip header / malformed
            try:
                xy = np.array([float(v) for v in t[:8]], dtype=np.float64)
                diff = int(float(t[9]))
            except ValueError:
                continue
            q = xy.reshape(4, 2)
            quads.append(q)
            w = np.linalg.norm(q[1] - q[0])
            h = np.linalg.norm(q[2] - q[1])
            shorts.append(min(w, h))
            diffs.append(diff)
            patches.append(p.stem)
    return (np.asarray(quads, dtype=np.float64),
            np.asarray(shorts, dtype=np.float64),
            np.asarray(diffs, dtype=np.int16),
            patches)


def tokens_for_quads(quads: np.ndarray, patch_px: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (area_equiv_tokens, n_centers_inside) for each quad at a given stride."""
    ngrid = IMG // patch_px
    centers = (np.arange(ngrid) + 0.5) * patch_px
    n = len(quads)
    area_equiv = np.empty(n, dtype=np.float64)
    centers_inside = np.zeros(n, dtype=np.int32)
    for i in range(n):
        q = quads[i]
        area_equiv[i] = abs(cv2.contourArea(q.astype(np.float32))) / (patch_px * patch_px)
        x0, y0 = q[:, 0].min(), q[:, 1].min()
        x1, y1 = q[:, 0].max(), q[:, 1].max()
        i0 = max(int(np.floor(x0 / patch_px)), 0)
        i1 = min(int(np.ceil(x1 / patch_px)), ngrid)
        j0 = max(int(np.floor(y0 / patch_px)), 0)
        j1 = min(int(np.ceil(y1 / patch_px)), ngrid)
        cand_x = centers[i0:i1]
        cand_y = centers[j0:j1]
        if cand_x.size == 0 or cand_y.size == 0:
            continue
        gx, gy = np.meshgrid(cand_x, cand_y)
        pts = np.stack([gx.ravel(), gy.ravel()], axis=1)
        inside = np.array([point_in_quad(tuple(pt), q) for pt in pts], dtype=bool)
        centers_inside[i] = int(inside.sum())
    return area_equiv, centers_inside


def step_a() -> dict:
    quads, shorts, diffs, patches = parse_label_txt(VAL_GT)
    keep = diffs == 0
    quads, shorts = quads[keep], shorts[keep]
    print(f"[A] parsed GT: total={len(diffs)} difficult0={int(keep.sum())}")

    # Two grids matter:
    #   stride 16 = ViT-S/16plus patch tokens (what the backbone sees, §9.2 wording);
    #   stride 8  = finest decoder feature map P3 (128x128, measured in
    #               q1_feature_levels.json: encoder outputs stride 8/16/32).
    area16, ins16 = tokens_for_quads(quads, PATCH)
    area8, ins8 = tokens_for_quads(quads, PATCH // 2)
    # conservative bbox-ceil upper bound
    w = np.linalg.norm(quads[:, 1] - quads[:, 0], axis=1)
    h = np.linalg.norm(quads[:, 2] - quads[:, 1], axis=1)
    bbox_ceil = np.ceil(w / PATCH) * np.ceil(h / PATCH)

    sidx = bin_idx(shorts, SIZE_EDGES)
    slab = bin_labels(SIZE_EDGES)
    patches_arr = np.array(patches, dtype=object)
    groups = np.array([str(p)[:5] for p in patches_arr[keep]], dtype=object)

    res = {
        "universe": {"n_total_gt": int(len(diffs)), "n_difficult0": int(keep.sum()),
                     "patch_size_px": PATCH, "grid": [NGRID, NGRID],
                     "tokens_per_image": int(NGRID * NGRID),
                     "level_note": ("stride 16 = ViT patch tokens; stride 8 = decoder P3 cells "
                                    "(encoder outputs stride 8/16/32 per q1_feature_levels.json)")},
        "overall": {
            "area_equiv_tokens_mean": float(area16.mean()),
            "area_equiv_tokens_median": float(np.median(area16)),
            "bbox_ceil_tokens_mean": float(bbox_ceil.mean()),
            "hit_rate_ge1_center": float((ins16 >= 1).mean()),
            "rate_0_centers": float((ins16 == 0).mean()),
            "rate_ge4_centers": float((ins16 >= 4).mean()),
            "stride8_area_equiv_cells_mean": float(area8.mean()),
            "stride8_hit_rate_ge1_center": float((ins8 >= 1).mean()),
        },
        "by_size": {},
    }
    for i, lab in enumerate(slab):
        m = sidx == i
        if not m.any():
            res["by_size"][lab] = None
            continue
        hit = (ins16[m] >= 1).astype(np.float64)
        hlo, hhi = cluster_bootstrap_rate(hit, groups[m])
        res["by_size"][lab] = {
            "n": int(m.sum()),
            "frac": float(m.mean()),
            "short_median_px": float(np.median(shorts[m])),
            "area_equiv_tokens_mean": float(area16[m].mean()),
            "area_equiv_tokens_median": float(np.median(area16[m])),
            "bbox_ceil_tokens_mean": float(bbox_ceil[m].mean()),
            "centers_inside_mean": float(ins16[m].mean()),
            "centers_inside_median": float(np.median(ins16[m])),
            "hit_rate_ge1_center": float(hit.mean()),
            "hit_rate_ci": [hlo, hhi],
            "rate_0_centers": float((ins16[m] == 0).mean()),
            "rate_ge4_centers": float((ins16[m] >= 4).mean()),
            "stride8_area_equiv_cells_mean": float(area8[m].mean()),
            "stride8_centers_inside_mean": float(ins8[m].mean()),
            "stride8_hit_rate_ge1_center": float((ins8[m] >= 1).mean()),
            "stride8_rate_0_centers": float((ins8[m] == 0).mean()),
        }
    return res


# ---------------------------------------------------------------------------
# Step B: attention mass inside GT by size
# ---------------------------------------------------------------------------
def step_b() -> dict:
    z = np.load(VAL_NPZ, allow_pickle=True)
    meta = json.loads((VAL_NPZ.parent / (VAL_NPZ.name + ".meta.json")).read_text(encoding="utf-8"))
    H = meta["attn_geometry"]["n_heads"]
    P = sum(meta["attn_geometry"]["num_points_list"])
    n = len(z["q"])
    short = np.asarray(z["short"], dtype=np.float64)
    ie = np.asarray(z["ie"], dtype=np.float64)
    ip = np.asarray(z["ip"], dtype=np.float64)
    il = np.asarray(z["il"], dtype=np.float64)
    gtc = np.asarray(z["gt_corners"], dtype=np.float64).reshape(n, 4, 2)
    s_loc = np.asarray(z["s_loc"], dtype=np.float64).reshape(n, H * P, 2)
    s_w = np.asarray(z["s_w"], dtype=np.float64).reshape(n, H * P)
    groups = orig_ids(z["patch"])

    loc_px = s_loc * IMG
    inside = np.zeros((n, H * P), dtype=bool)
    for i in range(n):
        q = gtc[i]
        x0, y0 = q[:, 0].min(), q[:, 1].min()
        x1, y1 = q[:, 0].max(), q[:, 1].max()
        if x1 < 0 or y1 < 0:
            continue
        inside[i] = [point_in_quad((float(px), float(py)), q) for px, py in loc_px[i]]

    mass = s_w
    mass_inside = (mass * inside).sum(axis=1) / mass.sum(axis=1).clip(1e-12)
    inside_ratio = inside.mean(axis=1)

    pre = (ie >= 0.5) & (ip >= 0.5)
    sidx = bin_idx(short, SIZE_EDGES)
    slab = bin_labels(SIZE_EDGES)

    def stats(mask):
        if not mask.any():
            return None
        m = mass_inside[mask]
        lo, hi = cluster_bootstrap_median(m, groups[mask])
        r = inside_ratio[mask]
        return {
            "n": int(mask.sum()),
            "attn_mass_inside_median": float(np.median(m)),
            "attn_mass_inside_median_ci": [float(lo), float(hi)],
            "attn_mass_inside_mean": float(m.mean()),
            "inside_point_ratio_median": float(np.median(r)),
        }

    res = {
        "row_set": "pre-covered rows (ie>=0.5 & ip>=0.5)",
        "npz": str(VAL_NPZ),
        "attn_geometry": meta["attn_geometry"],
        "overall_pre_covered": stats(pre),
        "by_size_pre_covered": {},
    }
    for i, lab in enumerate(slab):
        res["by_size_pre_covered"][lab] = stats(pre & (sidx == i))
    return res


# ---------------------------------------------------------------------------
# Step C: hit/coverage curves by size
# ---------------------------------------------------------------------------
def step_c() -> dict:
    def legacy_table(short, cov50):
        out = {}
        names = ["<16", "16-32", "32-96", ">=96"]
        for (a, b), nm in zip(LEGACY, names):
            m = (short >= a) & (short < b)
            out[nm] = {"n": int(m.sum()),
                       "cov50": float(cov50[m].mean()) if m.any() else None}
        return out

    # encoder top-k
    enc = json.loads(ENC_JSON.read_text(encoding="utf-8"))
    erows = enc["rows"]
    eshort = np.array([r["short"] for r in erows], dtype=np.float64)
    eiou = np.array([r["best_iou"] for r in erows], dtype=np.float64)
    ecov = eiou >= 0.5

    # decoder layers
    cz = np.load(COV_NPZ, allow_pickle=True)
    dshort = np.asarray(cz["short"], dtype=np.float64)
    li = np.asarray(cz["layer_iou"], dtype=np.float64)
    diff = np.asarray(cz["difficult"])
    keep = diff == 0
    dshort, li = dshort[keep], li[keep]
    d0 = li[:, 0] >= 0.5
    dfin = li[:, -1] >= 0.5

    # pre-covered / lost (encoder-covered universe)
    z = np.load(VAL_NPZ, allow_pickle=True)
    vshort = np.asarray(z["short"], dtype=np.float64)
    ie = np.asarray(z["ie"], dtype=np.float64)
    ip = np.asarray(z["ip"], dtype=np.float64)
    il = np.asarray(z["il"], dtype=np.float64)
    pre_cov = (ie >= 0.5) & (ip >= 0.5)
    lost = pre_cov & (il < 0.5)

    res = {
        "universe": {
            "encoder_rows": int(len(eshort)),
            "decoder_rows_difficult0": int(len(dshort)),
            "l0_vis_rows_encoder_covered": int(len(vshort)),
        },
        "legacy_crosscheck": {
            "encoder_cov50_by_legacy_bins": legacy_table(eshort, ecov),
            "decoder_l0_cov50_by_legacy_bins": legacy_table(dshort, d0),
            "decoder_final_cov50_by_legacy_bins": legacy_table(dshort, dfin),
            "expected_from_docs": {
                "encoder": {"<16": 0.829, "16-32": 0.893, "32-96": 0.932, ">=96": 0.964},
                "decoder_l0": {"<16": 0.469, "16-32": 0.679, "32-96": None, ">=96": 0.965},
                "decoder_final": {"<16": 0.480, "16-32": 0.677, "32-96": None, ">=96": 0.965},
            },
        },
        "by_size": {},
    }
    slab = bin_labels(SIZE_EDGES)
    esidx = bin_idx(eshort, SIZE_EDGES)
    dsidx = bin_idx(dshort, SIZE_EDGES)
    vsidx = bin_idx(vshort, SIZE_EDGES)
    for i, lab in enumerate(slab):
        me, md, mv = esidx == i, dsidx == i, vsidx == i
        if not me.any() and not md.any():
            res["by_size"][lab] = None
            continue
        res["by_size"][lab] = {
            "n_encoder": int(me.sum()),
            "encoder_cov50": float(ecov[me].mean()) if me.any() else None,
            "encoder_mean_iou": float(eiou[me].mean()) if me.any() else None,
            "n_decoder": int(md.sum()),
            "decoder_l0_cov50": float(d0[md].mean()) if md.any() else None,
            "decoder_final_cov50": float(dfin[md].mean()) if md.any() else None,
            "n_l0_vis": int(mv.sum()),
            "pre_covered_rate": float(pre_cov[mv].mean()) if mv.any() else None,
            "l0_lost_rate_of_pre": float(lost[mv].sum() / max(pre_cov[mv].sum(), 1)) if mv.any() else None,
        }
    return res


def figure(a: dict, c: dict) -> None:
    slab = bin_labels(SIZE_EDGES)
    x = np.arange(len(slab))
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    ax = axes[0]
    y = [a["by_size"][lb]["area_equiv_tokens_mean"] if a["by_size"][lb] else np.nan for lb in slab]
    ax.plot(x, y, "o-", color="tab:blue", label="ViT tokens = area/16² (backbone)")
    y8 = [a["by_size"][lb]["stride8_area_equiv_cells_mean"] if a["by_size"][lb] else np.nan for lb in slab]
    ax.plot(x, y8, "s-", color="tab:olive", label="P3 cells = area/8² (decoder finest)")
    yb = [a["by_size"][lb]["bbox_ceil_tokens_mean"] if a["by_size"][lb] else np.nan for lb in slab]
    ax.plot(x, yb, "^--", color="tab:cyan", label="bbox-ceil upper bound (stride 16)")
    ax.axhline(1.0, color="k", ls=":", lw=1)
    ax.text(len(slab) - 1.05, 1.05, "1 unit", fontsize=8, ha="right")
    ax.set_yscale("log")
    ax.set_xticks(x); ax.set_xticklabels(slab, rotation=20)
    ax.set_xlabel("GT short side (px)"); ax.set_ylabel("tokens / cells per object (log)")
    ax.set_title("Q1a: token budget vs size (ViT/16 and P3/8)")
    ax.legend(fontsize=8); ax.grid(alpha=0.3, which="both")

    ax = axes[1]
    hit = [a["by_size"][lb]["hit_rate_ge1_center"] if a["by_size"][lb] else np.nan for lb in slab]
    ax.plot(x, np.array(hit) * 100, "o-", color="tab:green", label=">=1 ViT token center inside GT")
    hit8 = [a["by_size"][lb]["stride8_hit_rate_ge1_center"] if a["by_size"][lb] else np.nan for lb in slab]
    ax.plot(x, np.array(hit8) * 100, "s-", color="tab:olive", label=">=1 P3 cell center inside GT")
    enc = [c["by_size"][lb]["encoder_cov50"] if c["by_size"][lb] else np.nan for lb in slab]
    d0 = [c["by_size"][lb]["decoder_l0_cov50"] if c["by_size"][lb] else np.nan for lb in slab]
    dfin = [c["by_size"][lb]["decoder_final_cov50"] if c["by_size"][lb] else np.nan for lb in slab]
    ax.plot(x, np.array(enc) * 100, "s--", color="tab:gray", label="encoder top-k cov@0.5")
    ax.plot(x, np.array(d0) * 100, "^-", color="tab:orange", label="decoder L0 cov@0.5")
    ax.plot(x, np.array(dfin) * 100, "v-", color="tab:red", label="decoder final cov@0.5")
    ax.set_xticks(x); ax.set_xticklabels(slab, rotation=20)
    ax.set_xlabel("GT short side (px)"); ax.set_ylabel("%")
    ax.set_title("Q1b: token hit rate vs encoder/decoder coverage")
    ax.legend(fontsize=8); ax.grid(alpha=0.3); ax.set_ylim(0, 105)

    ax = axes[2]
    pre = [c["by_size"][lb]["pre_covered_rate"] if c["by_size"][lb] else np.nan for lb in slab]
    lostr = [c["by_size"][lb]["l0_lost_rate_of_pre"] if c["by_size"][lb] else np.nan for lb in slab]
    ax.plot(x, np.array(pre) * 100, "o-", color="tab:blue", label="pre-covered | encoder hit")
    ax.plot(x, np.array(lostr) * 100, "s-", color="tab:red", label="L0 lost | pre-covered")
    ax.set_xticks(x); ax.set_xticklabels(slab, rotation=20)
    ax.set_xlabel("GT short side (px)"); ax.set_ylabel("%")
    ax.set_title("Q1c: pre-coverage and L0 loss (encoder-covered universe)")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(OUT / "q1_hitrate_curves.png", dpi=150)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    print("=== Q1 step A: token arithmetic ===")
    a = step_a()
    save_json(OUT / "q1_token_by_size.json", a)
    for lb in bin_labels(SIZE_EDGES):
        d = a["by_size"][lb]
        if d is None:
            print(f"  {lb:10s} (empty)")
            continue
        print(f"  {lb:10s} n={d['n']:7d} tok16_area={d['area_equiv_tokens_mean']:7.3f} "
              f"centers16={d['centers_inside_mean']:6.3f} hit16={d['hit_rate_ge1_center'] * 100:5.1f}% "
              f"CI[{d['hit_rate_ci'][0] * 100:5.1f},{d['hit_rate_ci'][1] * 100:5.1f}] "
              f"zero16={d['rate_0_centers'] * 100:5.1f}% | "
              f"cells8={d['stride8_area_equiv_cells_mean']:7.3f} "
              f"hit8={d['stride8_hit_rate_ge1_center'] * 100:5.1f}% "
              f"zero8={d['stride8_rate_0_centers'] * 100:5.1f}%")

    print("\n=== Q1 step B: attention mass inside GT ===")
    b = step_b()
    save_json(OUT / "q1_attention_by_size.json", b)
    ov = b["overall_pre_covered"]
    print(f"  overall pre-covered: n={ov['n']} mass_inside_med={ov['attn_mass_inside_median']:.4f} "
          f"inside_ratio_med={ov['inside_point_ratio_median']:.4f}")
    for lb in bin_labels(SIZE_EDGES):
        d = b["by_size_pre_covered"][lb]
        if d is None:
            print(f"  {lb:10s} (empty)")
            continue
        print(f"  {lb:10s} n={d['n']:7d} mass_inside_med={d['attn_mass_inside_median']:.4f} "
              f"CI[{d['attn_mass_inside_median_ci'][0]:.4f},{d['attn_mass_inside_median_ci'][1]:.4f}] "
              f"inside_ratio_med={d['inside_point_ratio_median']:.4f}")

    print("\n=== Q1 step C: hit/coverage curves ===")
    c = step_c()
    save_json(OUT / "q1_coverage_by_size.json", c)
    lc = c["legacy_crosscheck"]
    print("  encoder legacy:", {k: (round(v["cov50"], 4) if v["cov50"] else None)
                                for k, v in lc["encoder_cov50_by_legacy_bins"].items()})
    print("  decoderL0 legacy:", {k: (round(v["cov50"], 4) if v["cov50"] else None)
                                  for k, v in lc["decoder_l0_cov50_by_legacy_bins"].items()})
    print("  decoderFin legacy:", {k: (round(v["cov50"], 4) if v["cov50"] else None)
                                   for k, v in lc["decoder_final_cov50_by_legacy_bins"].items()})
    for lb in bin_labels(SIZE_EDGES):
        d = c["by_size"][lb]
        if d is None:
            print(f"  {lb:10s} (empty)")
            continue
        print(f"  {lb:10s} enc={d['encoder_cov50'] * 100:5.1f}% L0={d['decoder_l0_cov50'] * 100:5.1f}% "
              f"fin={d['decoder_final_cov50'] * 100:5.1f}% pre={d['pre_covered_rate'] * 100:5.1f}% "
              f"lost={d['l0_lost_rate_of_pre'] * 100:5.1f}%")

    figure(a, c)
    print("\nwrote", OUT / "q1_token_by_size.json")
    print("wrote", OUT / "q1_attention_by_size.json")
    print("wrote", OUT / "q1_coverage_by_size.json")
    print("wrote", OUT / "q1_hitrate_curves.png")


if __name__ == "__main__":
    main()
