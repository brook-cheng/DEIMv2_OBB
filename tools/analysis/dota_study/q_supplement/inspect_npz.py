"""Read-only inspection of the unified val NPZ for the Q1-Q5 supplement experiments.

Prints keys/shapes/dtypes and the distributions needed to fix the Q4 binning and
the Q1 token arithmetic.  Does not write anything.
"""
from __future__ import annotations

import numpy as np

NPZ = "out/dota_study/l0_vis/l0_vis_val_full.npz"


def pct(v, qs=(0, 1, 5, 25, 50, 75, 95, 99, 100)):
    return np.percentile(np.asarray(v, dtype=np.float64), qs)


def main() -> None:
    z = np.load(NPZ, allow_pickle=True)
    print("=== keys ===")
    for k in z.files:
        a = z[k]
        print(f"{k:12s} {str(a.shape):18s} {a.dtype}")

    n = len(z["q"])
    print(f"\nrows={n}  patches={len(np.unique(z['patch']))}  classes={len(np.unique(z['cls']))}")

    s = z["short"]
    print("\n=== short side (px) ===")
    print("percentiles", np.round(pct(s), 3))
    edges = [0, 8, 12, 16, 24, 32, np.inf]
    idx = np.clip(np.searchsorted(edges, s, side="right") - 1, 0, len(edges) - 2)
    for i in range(len(edges) - 1):
        a, b = edges[i], edges[i + 1]
        m = idx == i
        lab = f"<{b:g}" if a == 0 else (f">={a:g}" if np.isinf(b) else f"[{a:g},{b:g})")
        print(f"  {lab:12s} n={int(m.sum()):7d} ({m.mean() * 100:6.2f}%)")

    print("\n=== IoU channels ie/ip/il ===")
    for k in ("ie", "ip", "il"):
        v = np.asarray(z[k], dtype=np.float64)
        print(f"  {k}: min={v.min():.4f} med={np.median(v):.4f} max={v.max():.4f}")

    print("\n=== box angle / size ===")
    for name in ("gt_box", "pre_box", "l0_box"):
        a = np.asarray(z[name], dtype=np.float64)
        print(f"  {name}: theta[{a[:, 4].min():.4f},{a[:, 4].max():.4f}] "
              f"w med={np.median(a[:, 2]):.5f} h med={np.median(a[:, 3]):.5f}")

    print("\n=== attention internals ===")
    for k in ("attn_ref", "s_loc", "s_w", "head_in", "head_out", "distance"):
        a = np.asarray(z[k], dtype=np.float64)
        print(f"  {k}: shape={a.shape} min={a.min():.4f} max={a.max():.4f} mean={a.mean():.4f}")

    print("\n=== gt_corners sanity (px) ===")
    c = np.asarray(z["gt_corners"], dtype=np.float64).reshape(-1, 4, 2)
    print("  x range", round(c[..., 0].min(), 2), round(c[..., 0].max(), 2))
    print("  y range", round(c[..., 1].min(), 2), round(c[..., 1].max(), 2))


if __name__ == "__main__":
    main()
