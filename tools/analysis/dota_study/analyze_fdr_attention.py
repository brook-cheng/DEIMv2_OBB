"""Analyze L0 attention-boundary probe for E1.5."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path("/mnt/d/cx/thired/deimv2_daod/out/dota_study/fdr_components")
OUT = ROOT / "summary_fdr_attention.json"


def stats(d, mask):
    def mean(k):
        return float(np.mean(d[k][mask])) if k in d else None
    return {
        "n": int(mask.sum()),
        "n_lin": mean("n_lin"), "n_sa": mean("n_sa"), "n_n1": mean("n_n1"),
        "n_ca": mean("n_ca"), "n_n3": mean("n_n3"), "n_gw": mean("n_gw"),
        "cos_lin_sa": mean("cos_lin_sa"), "cos_lin_n1": mean("cos_lin_n1"),
        "cos_n1_ca": mean("cos_n1_ca"), "cos_n1_n3": mean("cos_n1_n3"),
        "cos_ca_n3": mean("cos_ca_n3"), "cos_ca_gw": mean("cos_ca_gw"),
        "cos_gw_n3": mean("cos_gw_n3"),
    }


def residual_norm(n1, n2, c):
    return np.sqrt(np.maximum(n1 * n1 + n2 * n2 - 2 * n1 * n2 * c, 0))


def main():
    zs = [np.load(p, allow_pickle=True) for p in sorted(ROOT.glob("fdr_attention_val_shard*.npz"))]
    keys = zs[0].files
    d = {k: np.concatenate([z[k] for z in zs], 0) for k in keys}
    pre = d["ip"] >= 0.5
    lost = pre & (d["il"] < 0.5)
    kept = pre & (d["il"] >= 0.5)
    out = {"rows": len(pre), "lost": int(lost.sum()), "kept": int(kept.sum()),
           "lost_stats": stats(d, lost), "kept_stats": stats(d, kept)}
    # residual norms from norm+cosine
    out["residual"] = {}
    for name, m in [("lost", lost), ("kept", kept)]:
        a = d["n_lin"][m]; b = d["n_n1"][m]; c = d["cos_lin_n1"][m]
        self_res = residual_norm(a, b, c)
        ca = d["n_ca"][m]; n1 = d["n_n1"][m]; c2 = d["cos_n1_ca"][m]
        cross_res = residual_norm(n1, ca, c2)
        n3 = d["n_n3"][m]; c3 = d["cos_n1_n3"][m]
        head_res = residual_norm(n1, n3, c3)
        out["residual"][name] = {
            "self_res_median": float(np.median(self_res)),
            "cross_res_median": float(np.median(cross_res)),
            "head_res_median": float(np.median(head_res)),
            "head_res_over_n1": float(np.median(head_res / (n1 + 1e-9))),
        }
    print(json.dumps(out, ensure_ascii=False, indent=2)[:4000])
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
