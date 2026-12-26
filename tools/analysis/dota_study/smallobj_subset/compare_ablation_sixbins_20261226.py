"""Compare six-bin AP of completed small_cls6 ablation models (2026-12-26)."""
import json
from pathlib import Path

REPO = Path("/home/cx/cx_dir/projects/model_research/deimv2_daod")
D = REPO / "out/dota_study/q_supplement"
MODELS = [
    ("baseline_sfz", "s_fz baseline", "ap_cls6_sfz_best2_sixbins.json", "ap_cls6_sfz_sixbins.json", "ep48", "ep49"),
    ("d1_sch1", "d1_sch1 LtR", "ap_cls6_d1_sch1_best2_sixbins.json", "ap_cls6_d1_sch1_sixbins.json", "ep49", "ep49"),
    ("d1_sch2", "d1_sch2 LtD", "ap_cls6_d1_sch2_best2_sixbins.json", "ap_cls6_d1_sch2_sixbins.json", "ep34", "ep49"),
    ("d2_tinyformer", "d2_tinyformer PBM", "ap_cls6_d2_tinyformer_best2_sixbins.json", "ap_cls6_d2_tinyformer_sixbins.json", "ep49", "ep49"),
]
bins = ["<8", "[8,12)", "[12,16)", "[16,24)", "[24,32)", ">=32"]


def load(name):
    p = D / name
    if not p.exists():
        return None
    return json.loads(p.read_text())


def fmt(v):
    return f"{v*100:.2f}"


print("=== OVERALL best_stg2 ===")
print("model | best_ep | AP50 | AP75 | mAP50-95 | P | R | F1")
data = {}
for key, label, fbest, flast, epb, epl in MODELS:
    b = load(fbest); l = load(flast)
    data[key] = (b, l)
    if b is None:
        print(f"{label} | best file missing {fbest}"); continue
    o = b["overall"]
    print(f"{label} | {epb} | {fmt(o['AP50'])} | {fmt(o['AP75'])} | {fmt(o['mAP50_95'])} | {fmt(o['precision'])} | {fmt(o['recall'])} | {fmt(o['f1'])}")

print("\n=== OVERALL last ===")
print("model | last_ep | AP50 | AP75 | mAP50-95 | P | R | F1")
for key, label, fbest, flast, epb, epl in MODELS:
    l = data.get(key, (None, None))[1]
    if l is None:
        print(f"{label} | last file missing {flast}"); continue
    o = l["overall"]
    print(f"{label} | {epl} | {fmt(o['AP50'])} | {fmt(o['AP75'])} | {fmt(o['mAP50_95'])} | {fmt(o['precision'])} | {fmt(o['recall'])} | {fmt(o['f1'])}")

for metric in ("mAP50", "mAP75", "mAP50_95"):
    print(f"\n=== SIX-BIN {metric} (best_stg2) ===")
    hdr = "bin | " + " | ".join(label for _, label, *_ in MODELS)
    print(hdr)
    for b in bins:
        vals = []
        for key, label, *_ in MODELS:
            bd = data.get(key, (None, None))[0]
            vals.append(fmt(bd["by_size"][b][metric]) if bd is not None else "NA")
        print(f"{b} | " + " | ".join(vals))

print("\n=== DELTA vs baseline s_fz best_stg2 (pp, best_stg2) ===")
base = data["baseline_sfz"][0]
for key, label, fbest, flast, epb, epl in MODELS[1:]:
    b = data.get(key, (None, None))[0]
    if b is None: continue
    print(f"-- {label} --")
    for m, mname in (("AP50","AP50"),("AP75","AP75"),("mAP50_95","mAP")):
        print(f"  overall {mname}: {(b['overall'][m]-base['overall'][m])*100:+.2f}pp")
    for m in ("mAP50", "mAP50_95"):
        row = []
        for bn in bins:
            row.append(f"{bn}:{(b['by_size'][bn][m]-base['by_size'][bn][m])*100:+.2f}")
        print(f"  bins {m}: " + " ".join(row))

print("\n=== DELTA last vs baseline s_fz last (pp) ===")
base_l = data["baseline_sfz"][1]
for key, label, fbest, flast, epb, epl in MODELS[1:]:
    l = data.get(key, (None, None))[1]
    if l is None: continue
    print(f"{label}: AP50 {(l['overall']['AP50']-base_l['overall']['AP50'])*100:+.2f}pp, AP75 {(l['overall']['AP75']-base_l['overall']['AP75'])*100:+.2f}pp, mAP {(l['overall']['mAP50_95']-base_l['overall']['mAP50_95'])*100:+.2f}pp")
    row = []
    for bn in bins:
        row.append(f"{bn}:{(l['by_size'][bn]['mAP50']-base_l['by_size'][bn]['mAP50'])*100:+.2f}")
    print("  six-bin AP50 deltas: " + " ".join(row))

print("\n=== PER-CLASS AP50 (best_stg2) ===")
classes = list(data["baseline_sfz"][0]["overall"]["per_class"].keys())
print("class | " + " | ".join(label for _, label, *_ in MODELS))
for c in classes:
    vals = []
    for key, *_ in MODELS:
        b = data.get(key, (None, None))[0]
        vals.append(fmt(b["overall"]["per_class"][c]["AP50"]) if b is not None else "NA")
    print(c + " | " + " | ".join(vals))

print("\n=== LEGACY REFERENCE (same script, different recipes) ===")
for nm in ("ap_cls6_only6_sixbins.json", "ap_cls6_fz_sixbins.json", "ap_cls6_fullcls_sixbins.json"):
    d = load(nm)
    if d is None: continue
    o = d["overall"]
    print(f"{nm}: AP50={fmt(o['AP50'])} AP75={fmt(o['AP75'])} mAP={fmt(o['mAP50_95'])}")
