"""Compare s_fz against ft / fz / full-class on the same small_cls6 val six-bin AP."""
import json
from pathlib import Path

D = Path("/home/cx/cx_dir/projects/model_research/deimv2_daod/out/dota_study/q_supplement")
files = {
    "full": "ap_cls6_fullcls_sixbins.json",
    "ft": "ap_cls6_only6_sixbins.json",
    "fz": "ap_cls6_fz_sixbins.json",
    "sfz_last": "ap_cls6_sfz_sixbins.json",
    "sfz_best2": "ap_cls6_sfz_best2_sixbins.json",
}
datas = {k: json.loads((D / v).read_text()) for k, v in files.items()}

print("=== checkpoints ===")
for k, d in datas.items():
    print(f"  {k:10s} ckpt={d['checkpoint']}  n={d['n_patches']} infer_s={d.get('infer_s')}")

print("\n=== OVERALL ===")
print(f"{'model':10s} {'AP50':>8s} {'AP75':>8s} {'mAP50_95':>9s}")
for k in files:
    o = datas[k]["overall"]
    print(f"{k:10s} {o['AP50']:8.4f} {o['AP75']:8.4f} {o['mAP50_95']:9.4f}")

labels = datas["ft"]["labels"]
print("\n=== BY SIZE: AP50 ===")
hdr = f"{'bin':10s}" + "".join(f"{k:>12s}" for k in files) + f"{'sfz-ft':>10s}" + f"{'sfz-fz':>10s}"
print(hdr)
for lab in labels:
    row = f"{lab:10s}"
    for k in files:
        row += f"{datas[k]['by_size'][lab]['mAP50']:12.4f}"
    row += f"{datas['sfz_last']['by_size'][lab]['mAP50']-datas['ft']['by_size'][lab]['mAP50']:+10.4f}"
    row += f"{datas['sfz_last']['by_size'][lab]['mAP50']-datas['fz']['by_size'][lab]['mAP50']:+10.4f}"
    print(row)

print("\n=== BY SIZE: AP75 ===")
print(f"{'bin':10s}" + "".join(f"{k:>12s}" for k in files))
for lab in labels:
    row = f"{lab:10s}" + "".join(f"{datas[k]['by_size'][lab]['mAP75']:12.4f}" for k in files)
    print(row)

print("\n=== BY SIZE: mAP50_95 ===")
print(f"{'bin':10s}" + "".join(f"{k:>12s}" for k in files))
for lab in labels:
    row = f"{lab:10s}" + "".join(f"{datas[k]['by_size'][lab]['mAP50_95']:12.4f}" for k in files)
    print(row)

print("\n=== n_gt per bin (same across models) ===")
print({lab: datas["ft"]["by_size"][lab]["n_gt"] for lab in labels})
