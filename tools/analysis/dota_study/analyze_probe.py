import json
from pathlib import Path

import numpy as np

OUT = Path("/mnt/d/cx/thired/deimv2_daod/out/dota_study")
probe = json.loads((OUT / "probe_full/eval_report.json").read_text(encoding="utf-8"))
cov = np.load(OUT / "probe_full/coverage.npz")
li = cov["layer_iou"]
cls = cov["cls"]
short = cov["short"]
aspect = cov["aspect"]
dup = cov["dup50"]
diff = cov["difficult"]
mask = diff == 0
li, cls, short, aspect, dup = li[mask], cls[mask], short[mask], aspect[mask], dup[mask]

classes = [
    "plane", "baseball-diamond", "bridge", "ground-track-field",
    "small-vehicle", "large-vehicle", "ship", "tennis-court",
    "basketball-court", "storage-tank", "soccer-ball-field", "roundabout",
    "harbor", "swimming-pool", "helicopter", "container-crane",
]
L = li.shape[1]

print("=== coverage per layer (overall) ===")
for l in range(L):
    v = li[:, l]
    print(f"layer {l}: mean_iou={v.mean():.4f} cov30={(v>=0.3).mean():.4f} "
          f"cov50={(v>=0.5).mean():.4f} cov70={(v>=0.7).mean():.4f}")

print("\n=== coverage per layer by short-side bucket ===")
for lo, hi, name in [(0, 16, "<16"), (16, 32, "16-32"), (32, 96, "32-96"), (96, 1e9, ">=96")]:
    m = (short >= lo) & (short < hi)
    if m.sum() == 0:
        continue
    print(f"\n{name} (n={m.sum()}):")
    for l in range(L):
        v = li[m, l]
        print(f"  layer {l}: mean_iou={v.mean():.4f} cov50={(v>=0.5).mean():.4f}")

print("\n=== final coverage / duplicates by class ===")
for c in classes:
    m = cls == c
    if m.sum() == 0:
        continue
    v = li[m, -1]
    print(f"{c:22s} n={m.sum():6d} final_iou={v.mean():.4f} cov50={(v>=0.5).mean():.4f} "
          f"dup_mean={dup[m].mean():.2f} dup_frac={(dup[m]>1).mean():.3f}")

print("\n=== per-layer AP50 per class (final - layer0) ===")
for c in classes:
    a0 = probe["classes"]["0"][c]["ap50"] * 100
    a5 = probe["classes"][str(L - 1)][c]["ap50"] * 100
    print(f"{c:22s} L0={a0:6.2f} L5={a5:6.2f} delta={a5-a0:+6.2f}")

print("\n=== AP50 delta by consecutive layer (mean over classes) ===")
for l in range(1, L):
    d = np.mean([probe["classes"][str(l)][c]["ap50"] - probe["classes"][str(l - 1)][c]["ap50"]
                 for c in classes]) * 100
    d75 = np.mean([probe["classes"][str(l)][c]["ap75"] - probe["classes"][str(l - 1)][c]["ap75"]
                   for c in classes]) * 100
    print(f"{l-1}->{l}: dAP50={d:+.3f} dAP75={d75:+.3f}")
