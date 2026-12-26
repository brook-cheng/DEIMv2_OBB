import re
from pathlib import Path
REPO = Path("/home/cx/cx_dir/projects/model_research/deimv2_daod")
runs = {
    "baseline_sfz": REPO / "outputs/dota15_cls6_s_fz/train.log",
    "d1_sch1": REPO / "outputs/dota15_cls6_s_fz_d1_sch1/train.log",
    "d1_sch2": REPO / "outputs/dota15_cls6_s_fz_d1_sch2/train.log",
    "d2_tinyformer": REPO / "outputs/dota15_cls6_s_fz_d2_tinyformer/train.log",
    "d2_redhf": REPO / "outputs/dota15_cls6_s_fz_d2_redhf/train.log",
}
pat = re.compile(r"Validation Summary \(OBB\)[\s\S]{0,200}?AP @ IoU=0\.50\s*=\s*([0-9.]+)[\s\S]{0,80}?AP @ IoU=0\.75\s*=\s*([0-9.]+)[\s\S]{0,80}?mAP@0\.5:0\.95\s*=\s*([0-9.]+)")
data = {}
for k, p in runs.items():
    rows = [(i, float(a), float(b), float(c)) for i, (a, b, c) in enumerate(pat.findall(p.read_text(errors="ignore").replace("\r", "\n")))]
    data[k] = rows
    best = max(rows, key=lambda x: x[3])
    print(f"{k}: n_val={len(rows)} last={rows[-1] if rows else None} best_mAP={best}")

print("\n=== d1_sch2 final (all 50 epochs) last 8 ===")
for r in data["d1_sch2"][-8:]:
    print(r)
print("d1_sch2 final vs baseline final:", data["d1_sch2"][-1], data["baseline_sfz"][-1])
print("d1_sch2 best vs baseline best:", max(data["d1_sch2"], key=lambda x: x[3]), max(data["baseline_sfz"], key=lambda x: x[3]))

print("\n=== d2_redhf all val rows ===")
for r in data["d2_redhf"]:
    a, b, c = r[1:]
    _, a0, b0, c0 = data["baseline_sfz"][r[0]]
    print(f"ep{r[0]:2d}: redhf {a:.4f}/{b:.4f}/{c:.4f} | base {a0:.4f}/{b0:.4f}/{c0:.4f} | dAP50={a-a0:+.4f} dmAP={c-c0:+.4f}")
