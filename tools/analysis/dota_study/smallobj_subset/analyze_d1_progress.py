import re
from pathlib import Path

REPO = Path("/home/cx/cx_dir/projects/model_research/deimv2_daod")
RUNS = {
    "baseline_sfz": REPO / "outputs/dota15_cls6_s_fz/train.log",
    "d1_sch1": REPO / "outputs/dota15_cls6_s_fz_d1_sch1/train.log",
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
        print("  first:", rows[0], " last:", rows[-1])
        best = max(rows, key=lambda r: r[3])
        print("  best mAP50_95 so far:", best)

print("\n=== per-epoch validation (epoch index: AP50 / AP75 / mAP50-95) ===")
n = max(len(v) for v in data.values())
for i in range(n):
    line = f"epoch {i:2d}:"
    for name in RUNS:
        if i < len(data[name]):
            _, a, b, c = data[name][i]
            line += f"  {name}: {a:.4f} / {b:.4f} / {c:.4f}"
    print(line)

print("\n=== d1_sch1 - baseline_sfz (same epoch) ===")
for i in range(min(len(data["baseline_sfz"]), len(data["d1_sch1"]))):
    a1, b1, c1 = data["baseline_sfz"][i][1:]
    a2, b2, c2 = data["d1_sch1"][i][1:]
    print(f"epoch {i:2d}: dAP50={a2-a1:+.4f} dAP75={b2-b1:+.4f} dmAP={c2-c1:+.4f}")

# last training-loss line and last tqdm epoch
for name, p in RUNS.items():
    text = p.read_text(errors="ignore").replace("\r", "\n")
    ep = re.findall(r"^(Epoch \d+):\s+(\d+)%", text, re.M)
    print(f"\n{name}: last progress entry:", ep[-1] if ep else None)
