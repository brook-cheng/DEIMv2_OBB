"""Analyze layerwise FDR probe L0..L5."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path("/mnt/d/cx/thired/deimv2_daod/out/dota_study/fdr_sites")
OUT = ROOT / "summary_fdr_layers.json"


def main():
    zs = [np.load(p, allow_pickle=True) for p in sorted(ROOT.glob("fdr_layers_val_shard*.npz"))]
    keys = ["short", "ip", "layer_iou", "layer_distance"]
    z = {k: np.concatenate([x[k] for x in zs], 0) for k in keys}
    n, L = z["layer_iou"].shape
    pre = z["ip"] >= 0.5
    small = z["short"] < 16
    lost0 = pre & (z["layer_iou"][:, 0] < 0.5)
    print("rows", n, "layers", L, "pre", pre.sum(), "L0 lost", lost0.sum(), "small L0 lost", (lost0 & small).sum())
    out = {"rows": n, "layers": L, "pre_covered": int(pre.sum()),
           "l0_lost": int(lost0.sum()), "small_l0_lost": int((lost0 & small).sum()), "per_layer": {}}
    for l in range(L):
        c = z["layer_iou"][:, l] >= 0.5
        out["per_layer"][str(l)] = {
            "cov_all": float(c.mean()),
            "cov_pre": float(c[pre].mean()),
            "cov_small_pre": float(c[pre & small].mean()),
            "iou_mean": float(z["layer_iou"][:, l].mean()),
            "recovered_lost0": float(c[lost0].mean()) if lost0.any() else 0.0,
            "small_recovered_lost0": float(c[lost0 & small].mean()) if (lost0 & small).any() else 0.0,
        }
        print(l, out["per_layer"][str(l)])
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
