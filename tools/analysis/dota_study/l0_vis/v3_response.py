"""V3: fixed-target feature perturbation response of the L0 box head
(plan v1.3 section 4; corrected per review 20261120_0929 I06).

Protocol A: only head_input is perturbed; the pre box, angle offset, and decode
basis stay fixed.  h(t) = h + t*sigma*u, u unit-norm, t in {-4,-2,-1,0,1,2,4},
sigma = median per-dim std of train head_in (frozen).

Directions (preset, frozen on train / head weights):
  lost_minus_kept_mean, to_kept_mean (per row), pca1, readout_w, readout_h
  NOTE: readout_w/readout_h are PRESET input-space directions built from the
  mean bin weights of the head0 last layer; they are not claimed to be the
  head's "true mode readout direction" (review 20261120_0929 I06).

Review corrections:
  * the sensitivity is reported in BOTH units: per t unit (sigma) and per raw
    feature-length unit (slope_per_raw_unit = slope_per_t / sigma);
  * per-row response ranges are recorded for every direction/t/dimension:
    mean_signed, median_abs, p95_abs, p99_abs, max_abs, frac(|d|>0.05), frac(|d|>0.1),
    plus lost/kept signed means -- the aggregate signed mean alone is not evidence
    for a per-sample upper bound;
  * the observation is descriptive only (no head-error attribution, R02).

Outputs: v3_metrics.json, v3_response_curves.png, v3_response_lost_kept.png
"""
from __future__ import annotations

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common import (  # noqa: E402
    load_frozen_config, load_train, load_val_unified, make_sets, load_model_heads,
    save_json, OUT_DIR,
)

DEVICE = "cuda:0"


def unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def row_stats(mode_delta: np.ndarray, lost_m: np.ndarray, kept_m: np.ndarray) -> dict:
    a = np.abs(mode_delta)
    return {
        "mean_signed": float(mode_delta.mean()),
        "median_signed": float(np.median(mode_delta)),
        "median_abs": float(np.median(a)),
        "p95_abs": float(np.percentile(a, 95)),
        "p99_abs": float(np.percentile(a, 99)),
        "max_abs": float(a.max()),
        "frac_abs_gt_0.05": float((a > 0.05).mean()),
        "frac_abs_gt_0.1": float((a > 0.1).mean()),
        "lost_mean_signed": float(mode_delta[lost_m].mean()) if lost_m.any() else None,
        "kept_mean_signed": float(mode_delta[kept_m].mean()) if kept_m.any() else None,
    }


def main():
    cfg = load_frozen_config()
    t_grid = np.array(cfg["v3"]["t_grid"], dtype=float)

    tr = load_train()
    va = load_val_unified()
    trs, vas = make_sets(tr), make_sets(va)

    mva = vas["pre"]
    h = va["head_in"][mva].astype(np.float32)
    lost_m = vas["lost"][np.where(mva)[0]]
    kept_m = vas["kept"][np.where(mva)[0]]
    N = len(h)
    print(f"val pre-covered rows: {N} (lost {int(lost_m.sum())}, kept {int(kept_m.sum())})")

    sigma = float(np.median(np.std(tr["head_in"], axis=0)))
    print(f"sigma (median per-dim std, train) = {sigma:.6f}")

    # ---- preset directions from train / head weights ----
    htr = tr["head_in"]
    mean_lost = htr[trs["lost"]].mean(0)
    mean_kept = htr[trs["kept"]].mean(0)
    u_lmk = unit(mean_lost - mean_kept)

    mu, sd = htr.mean(0), htr.std(0)
    sd[sd < 1e-8] = 1.0
    Hs = (htr - mu) / sd
    cov = np.cov(Hs.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    pca1 = eigvecs[:, -1]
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

    def head_modes(h_rows):
        x = torch.tensor(h_rows, dtype=torch.float32, device=DEVICE)
        with torch.no_grad():
            logits = head0(x).reshape(-1, 4, 33)
            dist4 = torch.softmax(logits, dim=-1) @ project
        d4 = dist4.cpu().numpy()
        return d4[:, 0] + d4[:, 2], d4[:, 1] + d4[:, 3]

    mw0, mh0 = head_modes(h)

    results = {
        "sigma": sigma,
        "sigma_units": "feature-std units (t); slope_per_raw_unit = slope_per_t / sigma",
        "n_rows": N,
        "t_grid": t_grid.tolist(),
        "directions": {},
        "direction_note": ("readout_w/readout_h are PRESET input-space directions built from the "
                           "mean bin weights of the head0 last layer; they are not evidence about "
                           "the head's true mode readout channel (review 20261120_0929 I06)."),
    }
    curves = {}
    for name, (kind, u) in directions.items():
        per_t = {}
        for t in t_grid:
            if kind == "per_row":
                d = mean_kept[None, :] - h
                nn = np.linalg.norm(d, axis=1, keepdims=True)
                nn[nn < 1e-12] = 1.0
                ht = h + (t * sigma) * (d / nn)
            else:
                ht = h + (t * sigma) * u
            mw, mh = head_modes(ht)
            per_t[int(t)] = {"mw": mw, "mh": mh}
        results["directions"][name] = {
            "kind": kind,
            "t_summary": {
                str(int(t)): {
                    "mw_mean": float(per_t[int(t)]["mw"].mean()),
                    "mw_std": float(per_t[int(t)]["mw"].std()),
                    "mh_mean": float(per_t[int(t)]["mh"].mean()),
                    "mh_std": float(per_t[int(t)]["mh"].std()),
                } for t in t_grid
            },
        }
        curves[name] = per_t
        print(f"  {name}: at t=+1  d_mode_w={float((per_t[1]['mw'] - mw0).mean()):+.4f} "
              f"d_mode_h={float((per_t[1]['mh'] - mh0).mean()):+.4f}")

    # ---- sensitivity (per t / per raw feature length) and per-row ranges ----
    ts = t_grid
    for name in directions:
        per_t = curves[name]
        mw = np.array([per_t[int(t)]["mw"] for t in ts])   # [T, N]
        mh = np.array([per_t[int(t)]["mh"] for t in ts])
        d_w = mw - mw0[None, :]
        d_h = mh - mh0[None, :]
        sens = {}
        for mode, arr in (("mode_w", mw), ("mode_h", mh)):
            dt = np.diff(ts)
            dm = np.diff(arr, axis=0) / dt[:, None]        # per t unit, [T-1,N]
            med_per_t = float(np.median(np.abs(dm)))
            sens[mode] = {
                "d_at_t1": float(arr[ts == 1].mean() - arr[ts == 0].mean()),
                "d_at_t2": float(arr[ts == 2].mean() - arr[ts == 0].mean()),
                "d_at_t4": float(arr[ts == 4].mean() - arr[ts == 0].mean()),
                "slopes": {
                    "median_abs_slope_per_t": med_per_t,
                    "median_abs_slope_per_raw_unit": med_per_t / sigma,
                    "slope_unit": "mode distance units per t (sigma) or per raw feature-length unit",
                    "frac_jump_gt3x": float((np.abs(dm) > 3 * med_per_t).mean()),
                },
                "per_row": {
                    str(int(t)): row_stats(
                        (d_w if mode == "mode_w" else d_h)[i], lost_m, kept_m)
                    for i, t in enumerate(ts)
                },
                "per_row_note": ("per_row[t] describes the cross-row distribution of the per-row "
                                 "response delta at that t; mean_signed is the aggregate signed "
                                 "mean, max_abs/p99_abs describe the per-sample range"),
            }
        results["directions"][name]["sensitivity"] = sens

    save_json(results, "v3_metrics.json")

    # ---------------- figures ----------------
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, (mode, key, color) in zip(axes,
                                      (("mode_w", "mw", "tab:blue"),
                                       ("mode_h", "mh", "tab:red"),
                                       ("d_mode_w", "mw", "tab:blue"))):
        for name in directions:
            per_t = curves[name]
            if mode == "d_mode_w":
                ys = np.array([(per_t[int(t)]["mw"] - mw0).mean() for t in ts])
            else:
                ys = np.array([per_t[int(t)][key].mean() for t in ts])
            ax.plot(ts, ys, marker="o", ms=4, label=name)
        if mode == "d_mode_w":
            ax.axhline(0, color="k", ls="--", lw=0.8)
            ax.set_ylabel("mean(d mode_w)")
        else:
            ax.set_ylabel(f"mean({mode})")
        ax.set_xlabel("t (feature-std units; displacement = t*sigma)")
        ax.set_title(f"V3  {mode} response to perturbation")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "v3_response_curves.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, (name, color) in zip(axes, (("readout_w", "tab:blue"), ("readout_h", "tab:red"))):
        per_t = curves[name]
        key = "mw" if name == "readout_w" else "mh"
        base0 = mw0 if key == "mw" else mh0
        for gname, gmask in (("lost", lost_m), ("kept", kept_m)):
            base = float(base0[gmask].mean())
            ys = [float(np.asarray(per_t[int(t)][key])[gmask].mean() - base) for t in ts]
            ax.plot(ts, ys, marker="o", ms=4, label=gname,
                    color="tab:red" if gname == "lost" else "tab:green")
        ax.axhline(0, color="k", ls="--", lw=0.8)
        ax.set_xlabel("t (feature-std units)")
        ax.set_ylabel(f"mean(d mode_{'w' if name == 'readout_w' else 'h'})")
        ax.set_title(f"V3  preset direction {name}, lost vs kept (descriptive)")
        ax.legend()
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "v3_response_lost_kept.png", dpi=150)
    plt.close(fig)

    print("V3 done")


if __name__ == "__main__":
    main()
