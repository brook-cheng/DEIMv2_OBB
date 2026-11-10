import json
from collections import Counter
from pathlib import Path

import numpy as np

p = Path("/mnt/d/cx/thired/deimv2_daod/out/dota_study/l0_stage_full.json")
rows = json.loads(p.read_text())
print("rows:", len(rows))
stages = ["enc_iou", "pre_iou", "l0_iou", "final_iou"]


def bucket(s):
    return "<16" if s < 16 else "16-32" if s < 32 else "32-96" if s < 96 else ">=96"


for t in (0.3, 0.5, 0.7):
    print(f"\n=== threshold {t} ===")
    for name, cond in [("small <16", lambda s: s < 16), (">=16", lambda s: s >= 16),
                       ("all", lambda s: True)]:
        sub = [r for r in rows if cond(r["short"])]
        enc_cov = [r for r in sub if r["enc_iou"] >= t]
        n = len(enc_cov)
        if not n:
            continue
        pre = sum(r["pre_iou"] >= t for r in enc_cov) / n * 100
        l0 = sum(r["l0_iou"] >= t for r in enc_cov) / n * 100
        fin = sum(r["final_iou"] >= t for r in enc_cov) / n * 100
        # element-wise loss between stages
        lost_pre = sum((r["enc_iou"] >= t) and (r["pre_iou"] < t) for r in enc_cov)
        lost_l0 = sum((r["pre_iou"] >= t) and (r["l0_iou"] < t) for r in enc_cov)
        lost_fin = sum((r["l0_iou"] >= t) and (r["final_iou"] < t) for r in enc_cov)
        gained = sum((r["pre_iou"] < t) and (r["l0_iou"] >= t) for r in enc_cov)
        print(f"  {name:10s}: enc_covered={n:5d} pre={pre:5.1f}% L0={l0:5.1f}% final={fin:5.1f}%")
        print(f"      enc->pre lost={lost_pre/n*100:5.1f}%  pre->L0 lost={lost_l0/n*100:5.1f}%  "
              f"L0->final lost={lost_fin/n*100:5.1f}%  pre->L0 gained={gained/n*100:5.1f}%")

print("\n=== median IoU by size ===")
for b in ["<16", "16-32", "32-96", ">=96"]:
    sub = [r for r in rows if bucket(r["short"]) == b]
    print(f"{b:5s} n={len(sub):6d} " + " ".join(f"{s}={np.median([r[s] for r in sub]):.3f}" for s in stages))

print("\n=== stage medians for encoder-covered small GTs (t=0.5) ===")
sub = [r for r in rows if r["short"] < 16 and r["enc_iou"] >= 0.5]
print("n", len(sub))
for s in stages:
    v = np.array([r[s] for r in sub])
    print(f"  {s}: median={np.median(v):.3f} mean={v.mean():.3f} "
          f"p10={np.percentile(v,10):.3f} p90={np.percentile(v,90):.3f}")
