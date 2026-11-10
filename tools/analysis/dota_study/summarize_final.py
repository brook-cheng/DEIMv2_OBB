import json
from pathlib import Path

OUT = Path("/mnt/d/cx/thired/deimv2_daod/out/dota_study")
enc_path = OUT / "encoder_topk_full_corrected.json"
if not enc_path.exists():
    enc_path = OUT / "encoder_topk_full.json"
enc = json.loads(enc_path.read_text())
tax = json.loads((OUT / "error_taxonomy.json").read_text())

print("=== encoder top-k candidate coverage ===")
print("n:", enc["summary"]["n"])
print("by size:", json.dumps(enc["summary"]["by_size"], ensure_ascii=False, indent=2))
print("classes (cov50 / mean_iou / selected-token level P3/P4/P5):")
for c, r in sorted(enc["summary"]["classes"].items(), key=lambda kv: kv[1]["cov50"]):
    print(f"  {c:22s} n={r['n']:5d} cov50={r['cov50']:.4f} cov30={r['cov30']:.4f} "
          f"iou={r['mean_iou']:.4f} levels={r['levels_mean']}")

print("\n=== error taxonomy ===")
classes = list(tax["classes"])
print("class                 layer  TP     class_err loc_err no_cand")
for c in ["small-vehicle", "container-crane", "bridge", "ship", "large-vehicle",
          "basketball-court", "swimming-pool", "plane", "tennis-court", "storage-tank"]:
    for li in (0, 5):
        r = tax["classes"][c][str(li)]
        print(f"{c:22s} L{li}   {r['tp']*100:5.1f}  {r['class_err']*100:6.1f}   "
              f"{r['loc_err']*100:5.1f}  {r['no_cand']*100:5.1f}")
# overall weighted by n
print("\noverall (weighted by GT count):")
for li in range(6):
    tps=ce=le=nc=n=0
    for c in classes:
        r = tax["classes"][c][str(li)]
        k = r["n"]
        tps += r["tp"]*k; ce += r["class_err"]*k; le += r["loc_err"]*k; nc += r["no_cand"]*k; n += k
    print(f" L{li}: TP={tps/n*100:5.1f} class_err={ce/n*100:5.1f} loc_err={le/n*100:5.1f} no_cand={nc/n*100:5.1f}")
