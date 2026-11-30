"""Compare patch AP of original vs head-only checkpoint (six bins)."""
import json
import os
from pathlib import Path

OUT = Path(os.environ.get("DSH_REPO_ROOT", ".")) / "out/dota_study/q_supplement"
o = json.loads((OUT / "ap_full_orig_sixbins.json").read_text())
h = json.loads((OUT / "ap_full_headonly_sixbins.json").read_text())
labels = o["labels"]

def g(d, key, lab):
    return d["overall"][key] if lab is None else d["by_size"][lab][key]

print("=== overall ===")
for k in ("AP50", "AP75", "mAP50_95"):
    a, b = g(o, k, None), g(h, k, None)
    print(f"  {k:10s} orig={a:.4f} headonly={b:.4f} delta={b-a:+.4f}")
print("\n=== by size (mAP50 / AP75 / mAP50_95) ===")
print(f"{'bin':10s} {'orig AP50':>10s} {'head AP50':>10s} {'delta':>8s} | {'orig AP75':>10s} {'head AP75':>10s} {'delta':>8s}")
for lab in labels:
    a50, b50 = g(o, "mAP50", lab), g(h, "mAP50", lab)
    a75, b75 = g(o, "mAP75", lab), g(h, "mAP75", lab)
    print(f"{lab:10s} {a50:10.4f} {b50:10.4f} {b50-a50:+8.4f} | {a75:10.4f} {b75:10.4f} {b75-a75:+8.4f}")
print("\n=== inference time ===")
print(f"  orig {o['infer_s']:.0f}s, headonly {h['infer_s']:.0f}s")
