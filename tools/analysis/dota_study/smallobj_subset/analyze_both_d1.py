import re
from pathlib import Path

REPO = Path("/home/cx/cx_dir/projects/model_research/deimv2_daod")
RUNS = {
    "baseline_sfz": REPO / "outputs/dota15_cls6_s_fz/train.log",
    "d1_sch1": REPO / "outputs/dota15_cls6_s_fz_d1_sch1/train.log",
    "d1_sch2": REPO / "outputs/dota15_cls6_s_fz_d1_sch2/train.log",
}
pat = re.compile(
    r"Validation Summary \(OBB\)[\s\S]{0,200}?AP @ IoU=0\.50\s*=\s*([0-9.]+)[\s\S]{0,80}?"
    r"AP @ IoU=0\.75\s*=\s*([0-9.]+)[\s\S]{0,80}?mAP@0\.5:0\.95\s*=\s*([0-9.]+)"
)
data = {}
for name, p in RUNS.items():
    text = p.read_text(errors="ignore").replace("\r", "\n")
    ms = pat.findall(text)
    rows = [(i, float(a), float(b), float(c)) for i, (a, b, c) in enumerate(ms)]
    data[name] = rows
    print(f"=== {name}: {len(rows)} validation summaries ===")
    if rows:
        print("  last:", rows[-1])
        best = max(rows, key=lambda r: r[3])
        print("  best mAP50_95:", best)

labels = {"baseline_sfz": "base", "d1_sch1": "sch1", "d1_sch2": "sch2"}

print("\n=== d1_sch1 vs baseline: epochs 34..end ===")
for i in range(34, len(data["d1_sch1"])):
    _, a, b, c = data["d1_sch1"][i]
    _, a0, b0, c0 = data["baseline_sfz"][i]
    print(f"ep{i:2d}: sch1 AP50={a:.4f} AP75={b:.4f} mAP={c:.4f} | base AP50={a0:.4f} mAP={c0:.4f} | dAP50={a-a0:+.4f} dmAP={c-c0:+.4f}")

print("\n=== d1_sch2 vs baseline and d1_sch1: all sch2 epochs ===")
for i in range(len(data["d1_sch2"])):
    _, a, b, c = data["d1_sch2"][i]
    _, a0, b0, c0 = data["baseline_sfz"][i]
    if i < len(data["d1_sch1"]):
        _, a1, b1, c1 = data["d1_sch1"][i]
        s1 = f"sch1 {a1:.4f}/{c1:.4f}"
    else:
        s1 = "sch1 n/a"
    print(f"ep{i:2d}: sch2 AP50={a:.4f} AP75={b:.4f} mAP={c:.4f} | base AP50={a0:.4f} mAP={c0:.4f} | {s1}")

print("\n=== d1_sch2 validation summary last 3 epochs (AP50/AP75/mAP/Precision/Recall/F1) ===")
text = RUNS["d1_sch2"].read_text(errors="ignore").replace("\r", "\n")
blocks = re.findall(r"Validation Summary \(OBB\)[\s\S]{0,500}?F1\s+\(max-F1\)\s+=\s+([0-9.]+)", text)
for r in blocks[-3:]:
    print("  F1:", r)
