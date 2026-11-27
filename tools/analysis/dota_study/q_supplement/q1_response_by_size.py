"""Q1 step B: head-input perturbation response vs object size (V3 protocol replay).

Same frozen protocol as tools/analysis/dota_study/l0_vis/v3_response.py
(frozen_config.json "v3"): h(t) = h + t*sigma*u on val pre-covered rows,
sigma = median per-dim std of train head_in, t in {-4,-2,-1,0,1,2,4},
directions = lost_minus_kept_mean / to_kept_mean / pca1 / readout_w / readout_h,
response = change of the head's mode readout (mw, mh) = (d0+d2, d1+d3).

Difference vs V3: this run keeps the PER-ROW response and bins it by GT short
side (<8, [8,12), [12,16), [16,24), [24,32), >=32) so the "response vs size"
curve exists.  V3 itself stays untouched; its global numbers are reproduced as a
sanity check (t=+1 mean d_mode for each direction).

Inference only: head weights are the frozen EMA checkpoint; no weight updates.

Outputs: out/dota_study/q_supplement/q1_response_by_size.json
         out/dota_study/q_supplement/q1_response_vs_size.png
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path("/mnt/d/cx/thired/deimv2_daod")
sys.path.insert(0, str(REPO / "tools/analysis/dota_study/l0_vis"))
from common import (  # noqa: E402
    load_train, load_val_unified, make_sets, load_model_heads, orig_ids,
)

OUT = REPO / "out/dota_study/q_supplement"
DEVICE = "cuda:0"
T_GRID = [-4, -2, -1, 0, 1, 2, 4]
SIZE_EDGES = [0.0, 8.0, 12.0, 16.0, 24.0, 32.0, np.inf]
BOOT, SEED, CI = 2000, 20261119, 0.95


def unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def save_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=float),
                    encoding="utf-8")


def bin_idx(v: np.ndarray, edges) -> np.ndarray:
    return np.clip(np.searchsorted(edges, v, side="right") - 1, 0, len(edges) - 2)


def bin_labels(edges) -> list[str]:
    out = []
    for i in range(len(edges) - 1):
        a, b = float(edges[i]), float(edges[i + 1])
        if a == 0.0:
            out.append(f"<{b:g}")
        elif math.isinf(b):
            out.append(f">={a:g}")
        else:
            out.append(f"[{a:g},{b:g})")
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


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    print("cuda available:", torch.cuda.is_available())
    tr = load_train()
    va = load_val_unified()
    trs, vas = make_sets(tr), make_sets(va)

    pre = vas["pre"]
    h = np.asarray(va["head_in"][pre], dtype=np.float32)
    short = np.asarray(va["short"][pre], dtype=np.float64)
    groups = orig_ids(np.asarray(va["patch"])[pre])
    N = len(h)
    sidx = bin_idx(short, SIZE_EDGES)
    slab = bin_labels(SIZE_EDGES)
    print(f"val pre-covered rows: {N}")

    sigma = float(np.median(np.std(tr["head_in"], axis=0)))
    print(f"sigma (median per-dim std, train) = {sigma:.6f}")

    htr = np.asarray(tr["head_in"], dtype=np.float64)
    u_lmk = unit(htr[trs["lost"]].mean(0) - htr[trs["kept"]].mean(0))
    mu, sd = htr.mean(0), htr.std(0)
    sd[sd < 1e-8] = 1.0
    cov = np.cov(((htr - mu) / sd).T)
    evals, evecs = np.linalg.eigh(cov)
    pca1 = evecs[:, -1]
    if pca1[np.argmax(np.abs(pca1))] < 0:
        pca1 = -pca1

    head0, project, reg_scale = load_model_heads(device=DEVICE)
    W = head0.layers[-1].weight.detach().cpu().numpy().reshape(4, 33, 256)
    u_rw = unit(W[0].mean(0) + W[2].mean(0))
    u_rh = unit(W[1].mean(0) + W[3].mean(0))

    directions = {
        "lost_minus_kept_mean": ("global", u_lmk),
        "to_kept_mean": ("per_row", None),
        "pca1": ("global", pca1),
        "readout_w": ("global", u_rw),
        "readout_h": ("global", u_rh),
    }
    kept_mean = htr[trs["kept"]].mean(0)

    def head_modes(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = torch.tensor(rows, dtype=torch.float32, device=DEVICE)
        with torch.no_grad():
            logits = head0(x).reshape(-1, 4, 33)
            dist4 = torch.softmax(logits, dim=-1) @ project
        d4 = dist4.cpu().numpy()
        return d4[:, 0] + d4[:, 2], d4[:, 1] + d4[:, 3]

    mw0, mh0 = head_modes(h)
    print(f"baseline mode_w mean={mw0.mean():.4f} mode_h mean={mh0.mean():.4f}")

    per_dir: dict = {}
    sanity = {}
    resp_rows: dict = {}
    for name, (kind, u) in directions.items():
        resp_w, resp_h = [], []
        for t in T_GRID:
            if kind == "per_row":
                d = kept_mean[None, :] - h
                nn = np.linalg.norm(d, axis=1, keepdims=True)
                nn[nn < 1e-12] = 1.0
                ht = h + (t * sigma) * (d / nn)
            else:
                ht = h + (t * sigma) * u
            mw, mh = head_modes(ht)
            resp_w.append(mw)
            resp_h.append(mh)
        mw_arr = np.array(resp_w, dtype=np.float64)   # [T, N]
        mh_arr = np.array(resp_h, dtype=np.float64)
        resp_rows[name] = (mw_arr, mh_arr)
        t1 = T_GRID.index(1)
        t0 = T_GRID.index(0)
        sanity[name] = {
            "d_mode_w_t1_mean": float((mw_arr[t1] - mw_arr[t0]).mean()),
            "d_mode_h_t1_mean": float((mh_arr[t1] - mh_arr[t0]).mean()),
        }
        per_dir[name] = {}
        for ti, t in enumerate(T_GRID):
            if t == 0:
                continue
            dw = np.abs(mw_arr[ti] - mw_arr[t0])
            dh = np.abs(mh_arr[ti] - mh_arr[t0])
            per_dir[name][str(t)] = {}
            for i, lab in enumerate(slab):
                m = sidx == i
                if not m.any():
                    per_dir[name][str(t)][lab] = None
                    continue
                per_dir[name][str(t)][lab] = {
                    "n": int(m.sum()),
                    "median_abs_dmode_w": float(np.median(dw[m])),
                    "median_abs_dmode_h": float(np.median(dh[m])),
                    "mean_abs_dmode": float(0.5 * (dw[m].mean() + dh[m].mean())),
                }

    # aggregate response index (mean over the 4 global directions, both modes, t=+1)
    t1, t0 = T_GRID.index(1), T_GRID.index(0)
    agg = np.zeros(N, dtype=np.float64)
    for name in ("lost_minus_kept_mean", "pca1", "readout_w", "readout_h"):
        mw_arr, mh_arr = resp_rows[name]
        agg += 0.5 * (np.abs(mw_arr[t1] - mw_arr[t0]) + np.abs(mh_arr[t1] - mh_arr[t0]))
    agg /= 4.0

    by_size = {}
    for i, lab in enumerate(slab):
        m = sidx == i
        if not m.any():
            by_size[lab] = None
            continue
        lo, hi = cluster_bootstrap_median(agg[m], groups[m])
        by_size[lab] = {
            "n": int(m.sum()),
            "response_index_median": float(np.median(agg[m])),
            "response_index_median_ci": [float(lo), float(hi)],
            "response_index_mean": float(agg[m].mean()),
            "short_median_px": float(np.median(short[m])),
        }

    res = {
        "protocol": "V3 replay (frozen_config v3); per-row response kept, binned by GT short side",
        "rows": "val pre-covered (ie>=0.5 & ip>=0.5)",
        "n_rows": int(N),
        "sigma": sigma,
        "t_grid": T_GRID,
        "response_index_def": ("mean over {lost_minus_kept_mean, pca1, readout_w, readout_h} "
                               "and over (mode_w, mode_h) of |mode(t=+1) - mode(t=0)|"),
        "v3_sanity_t1_mean_dmode": sanity,
        "direction_note": ("readout_w/readout_h are PRESET input-space directions from head0 last-layer "
                           "mean bin weights (review 20261120_0929 I06), not the head's true readout channel"),
        "overall": {
            "response_index_median": float(np.median(agg)),
            "response_index_mean": float(agg.mean()),
        },
        "by_size": by_size,
        "per_direction": per_dir,
        "size_edges_px": SIZE_EDGES,
    }
    save_json(OUT / "q1_response_by_size.json", res)

    # ---- figure ----------------------------------------------------------
    x = np.arange(len(slab))
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    ax = axes[0]
    y = [by_size[lb]["response_index_median"] if by_size[lb] else np.nan for lb in slab]
    lo = [by_size[lb]["response_index_median_ci"][0] if by_size[lb] else np.nan for lb in slab]
    hi = [by_size[lb]["response_index_median_ci"][1] if by_size[lb] else np.nan for lb in slab]
    y = np.array(y)
    ax.errorbar(x, y, yerr=[np.clip(y - lo, 0, None), np.clip(hi - y, 0, None)],
                capsize=3, color="tab:blue", marker="s",
                label="response index at t=+1 (median, 95% CI)")
    ax.set_xticks(x); ax.set_xticklabels(slab, rotation=20)
    ax.set_xlabel("GT short side (px)"); ax.set_ylabel("median |Δmode|")
    ax.set_title("Q1d: head-input response vs object size (V3 protocol replay)")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    ax = axes[1]
    for t, c in (("1", "tab:blue"), ("2", "tab:orange"), ("4", "tab:red")):
        ys = []
        for lb in slab:
            d = per_dir["pca1"].get(t, {}).get(lb)
            ys.append(np.nan if d is None else d["mean_abs_dmode"])
        ax.plot(x, ys, "o-", color=c, label=f"t={t} (pca1)")
    ax.set_xticks(x); ax.set_xticklabels(slab, rotation=20)
    ax.set_xlabel("GT short side (px)"); ax.set_ylabel("mean |Δmode| (pca1)")
    ax.set_title("Q1e: response magnitude vs size and perturbation amplitude")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "q1_response_vs_size.png", dpi=150)
    plt.close(fig)

    print("\n=== Q1 response vs size (t=+1 response index) ===")
    for lb in slab:
        d = by_size[lb]
        if d is None:
            print(f"  {lb:10s} (empty)")
            continue
        print(f"  {lb:10s} n={d['n']:7d} med={d['response_index_median']:.4f} "
              f"CI[{d['response_index_median_ci'][0]:.4f},{d['response_index_median_ci'][1]:.4f}] "
              f"mean={d['response_index_mean']:.4f}")
    print("\nv3 sanity (t=+1 mean d_mode):", json.dumps(sanity, ensure_ascii=False))
    print("\nwrote", OUT / "q1_response_by_size.json")
    print("wrote", OUT / "q1_response_vs_size.png")


if __name__ == "__main__":
    main()
