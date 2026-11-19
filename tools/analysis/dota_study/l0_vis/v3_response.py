"""V3: fixed-target feature perturbation response of the L0 box head
(plan v1.3 section 4). Protocol A: only head_input is perturbed; the pre box,
angle offset, and decode basis stay fixed.

h(t) = h + t*sigma*u, u unit-norm, t in {-4,-2,-1,0,1,2,4},
sigma = median per-dim std of train head_in (frozen).

Directions (frozen on train / head weights):
  lost_minus_kept_mean, to_kept_mean (per row), pca1, readout_w, readout_h

For each direction and t, run head0 -> dist4 -> (mode_w, mode_h), report
delta_pred_mode, normalized sensitivity, slope jumps / saturation.
Observational only (R02: no donor-endpoint interpretation).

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


def unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def main():
    cfg = load_frozen_config()
    v3c = cfg["v3"]
    t_grid = np.array(v3c["t_grid"], dtype=float)

    tr = load_train()
    va = load_val_unified()
    trs, vas = make_sets(tr), make_sets(va)

    mva = vas["pre"]
    h = va["head_in"][mva].astype(np.float32)
    pre = va["pre_box"][mva]
    gt = va["gt_box"][mva]
    il = va["il"][mva]
    ip = va["ip"][mva]
    lost_m = vas["lost"][np.where(mva)[0]]
    kept_m = vas["kept"][np.where(mva)[0]]
    N = len(h)
    print(f"val pre-covered rows: {N} (lost {int(lost_m.sum())}, kept {int(kept_m.sum())})")

    # sigma from train
    sigma = float(np.median(np.std(tr["head_in"], axis=0)))
    print(f"sigma (median per-dim std, train) = {sigma:.4f}")

    # ---- directions from train ----
    htr = tr["head_in"]
    mtr_lost = trs["lost"]
    mtr_kept = trs["kept"]
    mean_lost = htr[mtr_lost].mean(0)
    mean_kept = htr[mtr_kept].mean(0)
    u_lmk = unit(mean_lost - mean_kept)

    mu, sd = htr.mean(0), htr.std(0)
    sd[sd < 1e-8] = 1.0
    Hs = (htr - mu) / sd
    cov = np.cov(Hs.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    pca1 = eigvecs[:, -1]
    if pca1[np.argmax(np.abs(pca1))] < 0:
        pca1 = -pca1

    # readout directions from head0 last layer
    head0, project, reg_scale = load_model_heads(device="cuda:0")
    W = head0.layers[-1].weight.detach().cpu().numpy()  # [132, 256]
    W = W.reshape(4, 33, 256)
    u_rw = unit((W[0].mean(0) + W[2].mean(0)))
    u_rh = unit((W[1].mean(0) + W[3].mean(0)))

    directions = {
        "lost_minus_kept_mean": ("global", u_lmk),
        "to_kept_mean": ("per_row", None),
        "pca1": ("global", pca1),
        "readout_w": ("global", u_rw),
        "readout_h": ("global", u_rh),
    }

    # ---- head0 forward helper (GPU) ----
    def head_modes(h_rows):
        x = torch.tensor(h_rows, dtype=torch.float32, device="cuda:0")
        with torch.no_grad():
            logits = head0(x).reshape(-1, 4, 33)
            probs = torch.softmax(logits, dim=-1)
            dist4 = (probs @ project)
        d4 = dist4.cpu().numpy()
        return d4[:, 0] + d4[:, 2], d4[:, 1] + d4[:, 3]  # mode_w, mode_h

    # baseline modes at t=0 (once)
    mw0, mh0 = head_modes(h)

    results = {"sigma": sigma, "n_rows": N, "t_grid": t_grid.tolist(), "directions": {}}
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
        dw0 = per_t[1]["mw"] - mw0
        dh0 = per_t[1]["mh"] - mh0
        print(f"  {name}: at t=+1  d_mode_w={float(dw0.mean()):+.4f} "
              f"d_mode_h={float(dh0.mean()):+.4f}")

    # ---- sensitivity / slope / jump analysis ----
    ts = t_grid
    sens = {}
    for name in directions:
        per_t = curves[name]
        mw = np.array([per_t[int(t)]["mw"] for t in ts])   # [T, N]
        mh = np.array([per_t[int(t)]["mh"] for t in ts])   # [T, N]
        # slopes between consecutive t steps (per row), then aggregate
        def slope_stats(arr):
            dt = np.diff(ts)
            dm = np.diff(arr, axis=0) / dt[:, None]        # [T-1, N]
            med = float(np.median(np.abs(dm)))
            jumps = float((np.abs(dm) > 3 * med).mean())
            return {"median_abs_slope": med, "frac_jump_gt3x": jumps}
        sens[name] = {
            "mode_w": {"d_at_t1": float(mw[ts == 1].mean() - mw0.mean()),
                       "slopes": slope_stats(mw)},
            "mode_h": {"d_at_t1": float(mh[ts == 1].mean() - mh0.mean()),
                       "slopes": slope_stats(mh)},
        }
        results["directions"][name]["sensitivity"] = sens[name]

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
                ys = [per_t[int(t)]["mw"] - mw0 for t in ts]
                ys = np.array([y.mean() for y in ys])
            else:
                ys = np.array([per_t[int(t)][key].mean() for t in ts])
            ax.plot(ts, ys, marker="o", ms=4, label=name)
        if mode == "d_mode_w":
            ax.axhline(0, color="k", ls="--", lw=0.8)
            ax.set_ylabel("mean(d mode_w)")
        else:
            ax.set_ylabel(f"mean({mode})")
        ax.set_xlabel("t (feature-std units)")
        ax.set_title(f"V3  {mode} response to perturbation")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "v3_response_curves.png", dpi=150)
    plt.close(fig)

    # lost vs kept response for readout_w / readout_h
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, (name, color) in zip(axes, (("readout_w", "tab:blue"), ("readout_h", "tab:red"))):
        per_t = curves[name]
        key = "mw" if name == "readout_w" else "mh"
        base0 = mw0 if key == "mw" else mh0
        for gname, gmask in (("lost", lost_m), ("kept", kept_m)):
            base = float(base0[gmask].mean())
            ys = [float(np.mean(np.asarray(per_t[int(t)][key])[gmask]) - base) for t in ts]
            ax.plot(ts, ys, marker="o", ms=4, label=gname,
                    color="tab:red" if gname == "lost" else "tab:green")
        ax.axhline(0, color="k", ls="--", lw=0.8)
        ax.set_xlabel("t (feature-std units)")
        ax.set_ylabel(f"mean(d mode_{'w' if name == 'readout_w' else 'h'})")
        ax.set_title(f"V3  {name} response, lost vs kept")
        ax.legend()
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "v3_response_lost_kept.png", dpi=150)
    plt.close(fig)

    print("V3 done")


if __name__ == "__main__":
    main()
