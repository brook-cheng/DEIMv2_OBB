import json
from pathlib import Path

OUT = Path("/mnt/d/cx/thired/deimv2_daod/out/dota_study")


def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


layerA = load(OUT / "layerA/layerA_report.json")
probe = load(OUT / "probe_full/eval_report.json")

print("=== Layer A: patch-level AP (VOC07 11pt, difficult excluded) ===")
aps = [layerA["classes"][c]["ap50"] for c in layerA["classes"]]
print(f"mean mAP50 = {sum(aps)/len(aps)*100:.2f}")
for c, r in sorted(layerA["classes"].items(), key=lambda kv: kv[1]["ap50"]):
    print(f"  {c:22s} n={r['n_gt']:6d} AP50={r['ap50']*100:6.2f} AP75={r['ap75']*100:6.2f} "
          f"R50={r['recall50']*100:5.1f}% dup={r['dups']}")

print("\n=== Probe eval: per-layer mAP ===")
for l in range(probe["layers"]):
    print(f"  layer {l}: mAP50={probe['layer_mAP50'][str(l)]*100:6.2f} mAP75={probe['layer_mAP75'][str(l)]*100:6.2f}")

print("\n=== Probe eval: layer improvement (coverage IoU delta vs previous layer) ===")
for l, r in probe["layer_improvement"].items():
    li = int(l)
    print(f"  {li-1}->{li}: mean_delta={r['mean_delta']:+.4f} improved={r['frac_improved']*100:5.1f}% "
          f"degraded={r['frac_degraded']*100:5.1f}% unchanged={r['frac_unchanged']*100:5.1f}%")

print("\n=== Probe eval: coverage overall ===")
for l in range(probe["layers"]):
    c = probe["coverage"]["overall"]["all"]
    print(f"  layer {l}: mean_iou={c['layer_mean_iou'][l]:.4f} cov50={c['cov50']:.4f} n={c['n']}")

print("\n=== Probe eval: coverage by class (final layer mean IoU / cov50) ===")
for c, r in sorted(probe["coverage"]["by_class"].items(), key=lambda kv: kv[1]["mean_iou"]):
    print(f"  {c:22s} n={r['n']:6d} final_iou={r['layer_mean_iou'][-1]:.4f} cov50={r['cov50']:.4f}")

print("\n=== Probe eval: duplicates ===")
print(" overall:", probe["duplicates"]["overall"])
for c, r in sorted(probe["duplicates"]["by_class"].items(), key=lambda kv: -kv[1]["frac_gt_with_dup"]):
    print(f"  {c:22s} mean_dup={r['mean']:.2f} frac_gt_with_dup={r['frac_gt_with_dup']:.3f}")

print("\n=== Neck ablation: mean patch mAP ===")
variants = ["base", "zero_l0", "zero_l1", "zero_l2"]
neck = {v: load(OUT / f"neck_full/eval_{v}.json") for v in variants}
for v in variants:
    aps = [neck[v]["classes"][c]["ap50"] for c in neck[v]["classes"]]
    ap75s = [neck[v]["classes"][c]["ap75"] for c in neck[v]["classes"]]
    print(f"  {v:8s} mAP50={sum(aps)/len(aps)*100:6.2f} mAP75={sum(ap75s)/len(ap75s)*100:6.2f}")

print("\n=== Neck ablation: per-class AP50 delta vs base ===")
classes = list(neck["base"]["classes"])
print(f"  {'class':22s} {'base':>7s} {'zL0':>7s} {'zL1':>7s} {'zL2':>7s}")
for c in classes:
    b = neck["base"]["classes"][c]["ap50"] * 100
    row = [neck[v]["classes"][c]["ap50"] * 100 - b for v in variants[1:]]
    print(f"  {c:22s} {b:7.2f} " + " ".join(f"{d:+7.2f}" for d in row))
