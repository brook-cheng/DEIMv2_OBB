"""Transition analysis: encoder-covered GTs vs decoder layer coverage.

Matches encoder top-k rows with per-layer coverage rows by patch/class/geometry,
then quantifies how many encoder-covered small GTs lose coverage at decoder
layer 0 and whether they recover later.
"""
import json
from collections import Counter
from pathlib import Path

import numpy as np

OUT = Path("/mnt/d/cx/thired/deimv2_daod/out/dota_study")
enc = json.loads((OUT / "encoder_topk_full.json").read_text())
cov = np.load(OUT / "probe_full/coverage.npz")

# coverage rows: keep non-difficult
mask = cov["difficult"] == 0
cp = cov["patch"][mask]; cc = cov["cls"][mask]
cs = cov["short"][mask]; cl = cov["long"][mask]
ca = cov["angle"][mask]; casp = cov["aspect"][mask]
li = cov["layer_iou"][mask]

# key by rounded geometry
def key(p, c, s, l, a, asp):
    return (str(p), str(c), round(float(s), 1), round(float(l), 1),
            round(float(a), 1), round(float(asp), 2))

cov_map = {}
for i in range(len(cp)):
    k = key(cp[i], cc[i], cs[i], cl[i], ca[i], casp[i])
    cov_map.setdefault(k, []).append(i)

enc_rows = enc["rows"]
matched = 0
missing = 0
small = {"enc_ok": 0, "l0_ok": 0, "final_ok": 0, "l0_lost": 0, "l0_lost_final_ok": 0}
allg = {"enc_ok": 0, "l0_ok": 0, "final_ok": 0, "l0_lost": 0, "l0_lost_final_ok": 0}
for r in enc_rows:
    k = key(r["patch"], r["cls"], r["short"], r["long"], r["angle"], r["aspect"])
    idxs = cov_map.get(k)
    if not idxs:
        missing += 1
        continue
    matched += 1
    idx = idxs[0]
    eok = float(r["best_iou"]) >= 0.5
    l0 = float(li[idx, 0]) >= 0.5
    fin = float(li[idx, -1]) >= 0.5
    target = small if r["short"] < 16 else allg
    target["enc_ok"] += int(eok)
    target["l0_ok"] += int(l0)
    target["final_ok"] += int(fin)
    if eok and not l0:
        target["l0_lost"] += 1
        if fin:
            target["l0_lost_final_ok"] += 1

print(f"encoder rows={len(enc_rows)} matched={matched} missing={missing}")
for name, t in [("small <16px", small), ("all GT", allg)]:
    n = t["enc_ok"]
    print(f"\n{name}: encoder-covered GTs={n}")
    if n:
        print(f"  decoder layer0 coverage among encoder-covered: {t['l0_ok']/n*100:.1f}%")
        print(f"  lost at layer0: {t['l0_lost']/n*100:.1f}%")
        print(f"  lost at layer0 but recovered by final: {t['l0_lost_final_ok']/max(t['l0_lost'],1)*100:.1f}%")
    print(f"  final coverage among encoder-covered: {t['final_ok']/n*100:.1f}%")
    print(f"  (all-GT note: encoder coverage={t['enc_ok']}, l0={t['l0_ok']}, final={t['final_ok']})")

# layer transition for small GTs (coverage across layers)
m = cs < 16
print("\nsmall <16px, coverage@0.5 by layer:",
      [round(float((li[m, j] >= 0.5).mean() * 100), 1) for j in range(li.shape[1])])
m = cs >= 16
print(">=16px, coverage@0.5 by layer:",
      [round(float((li[m, j] >= 0.5).mean() * 100), 1) for j in range(li.shape[1])])
