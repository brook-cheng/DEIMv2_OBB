"""Correct transition analysis: among encoder-covered GTs, how many are covered at each decoder layer."""
import json
from pathlib import Path

import numpy as np

OUT = Path("/mnt/d/cx/thired/deimv2_daod/out/dota_study")
enc_path = OUT / "encoder_topk_full_corrected.json"
enc = json.loads(enc_path.read_text())
cov = np.load(OUT / "probe_full/coverage.npz")
mask = cov["difficult"] == 0
cp, cc = cov["patch"][mask], cov["cls"][mask]
cs, cl, ca, casp = cov["short"][mask], cov["long"][mask], cov["angle"][mask], cov["aspect"][mask]
li = cov["layer_iou"][mask]


def key(p, c, s, l, a, asp):
    return (str(p), str(c), round(float(s), 1), round(float(l), 1), round(float(a), 1), round(float(asp), 2))


cmap = {}
for i in range(len(cp)):
    cmap.setdefault(key(cp[i], cc[i], cs[i], cl[i], ca[i], casp[i]), []).append(i)

rows = []
missing = 0
for r in enc["rows"]:
    k = key(r["patch"], r["cls"], r["short"], r["long"], r["angle"], r["aspect"])
    if k not in cmap:
        missing += 1
        continue
    rows.append((float(r["best_iou"]), li[cmap[k][0]], float(r["short"])))
print("encoder rows=", len(enc["rows"]), "matched=", len(rows), "missing=", missing)

for threshold in (0.3, 0.5, 0.7):
    print(f"\n=== threshold {threshold} ===")
    for name, cond in [("small <16px", lambda s: s < 16), (">=16px", lambda s: s >= 16), ("all GT", lambda s: True)]:
        sub = [(e, L) for e, L, s in rows if cond(s) and e >= threshold]
        n = len(sub)
        if n == 0:
            continue
        l0 = np.array([L[0] >= threshold for _, L in sub])
        fin = np.array([L[-1] >= threshold for _, L in sub])
        lost = ~l0
        rec = fin[lost].mean() * 100 if lost.any() else 0.0
        print(f"  {name:12s}: enc_covered={n:6d} L0_cover={l0.mean()*100:5.1f}% "
              f"lost_at_L0={lost.mean()*100:5.1f}% recovered_among_lost={rec:5.1f}% "
              f"final_cover={fin.mean()*100:5.1f}%")
