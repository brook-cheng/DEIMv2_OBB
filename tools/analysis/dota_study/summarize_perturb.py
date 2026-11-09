import json
from pathlib import Path

P = Path("/mnt/d/cx/thired/deimv2_daod/out/dota_study/perturb_geo_subset")


def load(v):
    d = json.loads((P / f"eval_{v}.json").read_text())
    aps = [d["classes"][c]["ap50"] for c in d["classes"]]
    ap75 = [d["classes"][c]["ap75"] for c in d["classes"]]
    return sum(aps) / len(aps) * 100, sum(ap75) / len(ap75) * 100, d


print("=== geometry perturbation (1200-patch subset) ===")
base50, base75, base = load("base")
print(f"base: mAP50={base50:.2f} mAP75={base75:.2f}")
for v in ["rot90", "rot180", "flip_h", "flip_v"]:
    a50, a75, d = load(v)
    print(f"{v:8s}: mAP50={a50:.2f} ({a50-base50:+.2f}) mAP75={a75:.2f} ({a75-base75:+.2f})")
    worst = sorted(d["classes"].items(), key=lambda kv: kv[1]["ap50"] - base["classes"][kv[0]]["ap50"])[:3]
    print("   worst:", ", ".join(f"{c} {r['ap50']*100:.1f} ({(r['ap50']-base['classes'][c]['ap50'])*100:+.1f})" for c, r in worst))

# scale (if available)
S = Path("/mnt/d/cx/thired/deimv2_daod/out/dota_study/perturb_scale")
if S.exists():
    print("\n=== scale perturbation ===")
    baseline = None
    for v in ["0.5", "0.75", "1.25", "1.5"]:
        f = S / f"eval_{v}.json"
        if not f.exists():
            continue
        d = json.loads(f.read_text())
        aps = [d["classes"][c]["ap50"] for c in d["classes"]]
        ap75 = [d["classes"][c]["ap75"] for c in d["classes"]]
        print(f"scale {v:4s}: mAP50={sum(aps)/len(aps)*100:6.2f} mAP75={sum(ap75)/len(ap75)*100:6.2f}")
