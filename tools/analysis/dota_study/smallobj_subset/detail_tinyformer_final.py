import re
from pathlib import Path
REPO = Path("/home/cx/cx_dir/projects/model_research/deimv2_daod")
runs = {
    "baseline_sfz": REPO / "outputs/dota15_cls6_s_fz/train.log",
    "d1_sch1": REPO / "outputs/dota15_cls6_s_fz_d1_sch1/train.log",
    "d1_sch2": REPO / "outputs/dota15_cls6_s_fz_d1_sch2/train.log",
    "d2_tinyformer": REPO / "outputs/dota15_cls6_s_fz_d2_tinyformer/train.log",
}
pat = re.compile(r"Validation Summary \(OBB\)[\s\S]{0,200}?AP @ IoU=0\.50\s*=\s*([0-9.]+)[\s\S]{0,80}?AP @ IoU=0\.75\s*=\s*([0-9.]+)[\s\S]{0,80}?mAP@0\.5:0\.95\s*=\s*([0-9.]+)")
data = {}
for k, p in runs.items():
    rows = [(i, float(a), float(b), float(c)) for i, (a, b, c) in enumerate(pat.findall(p.read_text(errors="ignore").replace("\r", "\n")))]
    data[k] = rows
    best = max(rows, key=lambda x: x[3])
    print(f"{k}: n_val={len(rows)} last={rows[-1]} best_mAP={best}")

print("\n=== d2_tinyformer epochs 37..49 ===")
for i in range(37, len(data["d2_tinyformer"])):
    a, b, c = data["d2_tinyformer"][i][1:]
    a0, b0, c0 = data["baseline_sfz"][i][1:]
    print(f"ep{i:2d}: tiny {a:.4f}/{b:.4f}/{c:.4f} | base {a0:.4f}/{b0:.4f}/{c0:.4f} | dAP50={a-a0:+.4f} dAP75={b-b0:+.4f} dmAP={c-c0:+.4f}")

print("\n=== d2_tinyformer vs baseline best/last ===")
tlast = data["d2_tinyformer"][-1]; bbest = max(data["baseline_sfz"], key=lambda x: x[3]); blast = data["baseline_sfz"][-1]; tbest = max(data["d2_tinyformer"], key=lambda x: x[3]); s1best = max(data["d1_sch1"], key=lambda x: x[3])
print("tiny last:", tlast); print("tiny best:", tbest); print("base best:", bbest); print("base last:", blast); print("d1_sch1 best:", s1best)
print("tiny last vs base last: dAP50=%+.4f dAP75=%+.4f dmAP=%+.4f" % tuple(tlast[i]-blast[i] for i in (1,2,3)))
print("tiny best vs base best: dAP50=%+.4f dAP75=%+.4f dmAP=%+.4f" % tuple(tbest[i]-bbest[i] for i in (1,2,3)))
print("\n=== d1_sch2 latest validation ===")
s2 = data["d1_sch2"]
print("n_val:", len(s2), "last 4:", s2[-4:])
print("best so far:", max(s2, key=lambda x: x[3]))
