"""Summarize P8/P9 probe rows."""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

P = Path("/mnt/d/cx/thired/deimv2_daod/out/dota_study/p8_p9_subset.json")
rows = json.loads(P.read_text())
print("rows (encoder-covered):", len(rows))


def bucket(s):
    return "<16" if s < 16 else "16-32" if s < 32 else ">=32"


def summarize(sub, name):
    if not sub:
        return
    pre = np.array([r["ip"] for r in sub]); l0 = np.array([r["il"] for r in sub])
    fin = np.array([r["if"] for r in sub])
    lost = pre >= 0.5
    kept = l0[lost] >= 0.5
    print(f"\n{name}: n={len(sub)}")
    print(f"  coverage pre={np.mean(pre>=0.5)*100:.1f}% L0={np.mean(l0>=0.5)*100:.1f}% final={np.mean(fin>=0.5)*100:.1f}%")
    print(f"  among pre-covered: L0 kept={kept.mean()*100:.1f}% lost={100-kept.mean()*100:.1f}%")
    # component drift, split lost vs kept
    for label, mask in [("pre→L0 lost", (pre >= 0.5) & (l0 < 0.5)), ("pre→L0 kept", (pre >= 0.5) & (l0 >= 0.5))]:
        s = [r for r, m in zip(sub, mask) if m]
        if not s:
            continue
        print(f"  {label}: n={len(s)} dc={np.median([r['dc'] for r in s]):.4f} "
              f"|logw|={np.median([abs(r['logw']) for r in s]):.4f} "
              f"|logh|={np.median([abs(r['logh']) for r in s]):.4f} "
              f"dtheta={np.median([r['dtheta'] for r in s]):.4f}")
    # counterfactual coverage
    for mode in ["pre", "l0", "pre_xywh_l0_angle", "l0_xywh_pre_angle"]:
        cov = np.mean([r["cf"][mode] >= 0.5 for r in sub]) * 100
        print(f"  cf {mode:20s} cov50={cov:5.1f}%")
    # scores
    print(f"  scores pre={np.mean([r['pre_score'] for r in sub]):.4f} "
          f"L0={np.mean([r['l0_score'] for r in sub]):.4f} "
          f"final={np.mean([r['fin_score'] for r in sub]):.4f}")


for b in ["<16", "16-32", ">=32", "all"]:
    sub = rows if b == "all" else [r for r in rows if bucket(r["short"]) == b]
    summarize(sub, b)

# distance stats for lost/kept small
print("\n=== distance mean (5 dims) for <16 ===")
for label, mask in [("lost", [r for r in rows if r["short"] < 16 and r["ip"] >= 0.5 and r["il"] < 0.5]),
                    ("kept", [r for r in rows if r["short"] < 16 and r["ip"] >= 0.5 and r["il"] >= 0.5])]:
    ds = [r["dist"] for r in mask if r.get("dist")]
    if ds:
        a = np.array(ds)
        print(label, "n=", len(a), "mean", a.mean(0).round(3), "std", a.std(0).round(3))
