import json
from collections import defaultdict
from pathlib import Path

import numpy as np

OUT = Path("/mnt/d/cx/thired/deimv2_daod/out/dota_study")
cov = np.load(OUT / "probe_full/coverage.npz")
patch = cov["patch"]
cls = cov["cls"]
short = cov["short"]
aspect = cov["aspect"]
dup = cov["dup50"].astype(np.float32)
li = cov["layer_iou"]
diff = cov["difficult"]
keep = diff == 0
patch, cls, short, aspect, dup, li = (a[keep] for a in (patch, cls, short, aspect, dup, li))
last_iou = li[:, -1]

patches = defaultdict(lambda: {"n": 0, "q_used": 0.0, "q_small": 0.0, "q_med": 0.0, "q_large": 0.0,
                              "small_cov": [], "med_cov": [], "large_cov": [],
                              "n_small": 0, "n_med": 0, "n_large": 0})
for i, p in enumerate(patch):
    s = short[i]
    d = dup[i]
    rec = patches[p]
    rec["n"] += 1
    rec["q_used"] += d
    cov50 = 1.0 if last_iou[i] >= 0.5 else 0.0
    if s < 16:
        rec["q_small"] += d; rec["small_cov"].append(cov50); rec["n_small"] += 1
    elif s < 32:
        rec["q_med"] += d; rec["med_cov"].append(cov50); rec["n_med"] += 1
    else:
        rec["q_large"] += d; rec["large_cov"].append(cov50); rec["n_large"] += 1

print(f"patches with GT (non-difficult): {len(patches)}")
used = np.array([r["q_used"] for r in patches.values()])
print(f"queries overlapping GT>=0.5 per patch: mean={used.mean():.1f} median={np.median(used):.1f} "
      f"p90={np.percentile(used,90):.1f} max={used.max():.1f} frac>=300={np.mean(used>=300):.3f}")

# patches with small objects: relation between large-object query use and small coverage
rows = []
for p, r in patches.items():
    if r["n_small"] > 0:
        rows.append((r["q_large"], r["q_used"], np.mean(r["small_cov"]), r["n_small"], r["n_large"], r["n_med"]))
rows = np.array(rows)
print(f"patches with small GT: {len(rows)}")
q = np.argsort(-rows[:, 0])
print("top-10 patches by large-object query overlap -> small coverage:")
for j in q[:10]:
    print(f"  q_large={rows[j,0]:5.0f} q_used={rows[j,1]:5.0f} small_cov50={rows[j,2]:.3f} "
          f"n_small={rows[j,3]:.0f} n_med={rows[j,5]:.0f} n_large={rows[j,4]:.0f}")
# correlation
for col, name in [(0, "q_large"), (1, "q_used")]:
    x = rows[:, col]; y = rows[:, 2]
    print(f"corr({name}, small_cov50) = {np.corrcoef(x, y)[0,1]:.4f}")
# bucket by q_large
for lo, hi, name in [(0, 20, "q_large 0-20"), (20, 60, "20-60"), (60, 120, "60-120"), (120, 1e9, ">=120")]:
    m = (rows[:, 0] >= lo) & (rows[:, 0] < hi)
    if m.sum():
        print(f"{name}: patches={m.sum():5d} small_cov50={rows[m,2].mean():.3f} "
              f"small_per_patch={rows[m,3].mean():.1f}")

# class-level small coverage and duplication
print("\nclass-level small-object coverage / dup:")
for c in sorted(set(cls)):
    m = (cls == c)
    ms = m & (short < 16)
    if ms.sum() >= 20:
        print(f"{c:22s} n_small={ms.sum():6d} small_cov50={(last_iou[ms]>=0.5).mean():.3f} "
              f"small_dup_mean={dup[ms].mean():.2f} all_dup_mean={dup[m].mean():.2f}")
