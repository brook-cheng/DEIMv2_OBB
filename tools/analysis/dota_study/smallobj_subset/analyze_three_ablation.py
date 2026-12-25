import re
from pathlib import Path

REPO = Path("/home/cx/cx_dir/projects/model_research/deimv2_daod")
RUNS = {
    "baseline_sfz": REPO / "outputs/dota15_cls6_s_fz/train.log",
    "d1_sch1": REPO / "outputs/dota15_cls6_s_fz_d1_sch1/train.log",
    "d1_sch2": REPO / "outputs/dota15_cls6_s_fz_d1_sch2/train.log",
    "d2_tinyformer": REPO / "outputs/dota15_cls6_s_fz_d2_tinyformer/train.log",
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
    best = max(rows, key=lambda r: r[3]) if rows else None
    print(f"=== {name}: {len(rows)} val summaries | last={rows[-1] if rows else None} | best_mAP={best}")

print("\n=== d1_sch1 vs baseline (epochs 44..49) ===")
for i in range(44, len(data["d1_sch1"])):
    _, a, b, c = data["d1_sch1"][i]
    _, a0, b0, c0 = data["baseline_sfz"][i]
    print(f"ep{i:2d}: sch1 AP50={a:.4f} AP75={b:.4f} mAP={c:.4f} | base AP50={a0:.4f} AP75={b0:.4f} mAP={c0:.4f} | dAP50={a-a0:+.4f} dmAP={c-c0:+.4f}")

print("\n=== d1_sch2 (all val epochs) vs baseline ===")
for i in range(len(data["d1_sch2"])):
    _, a, b, c = data["d1_sch2"][i]
    _, a0, b0, c0 = data["baseline_sfz"][i]
    print(f"ep{i:2d}: sch2 AP50={a:.4f} AP75={b:.4f} mAP={c:.4f} | base AP50={a0:.4f} mAP={c0:.4f} | dAP50={a-a0:+.4f} dmAP={c-c0:+.4f}")

print("\n=== d2_tinyformer (all val epochs) vs baseline ===")
for i in range(len(data["d2_tinyformer"])):
    _, a, b, c = data["d2_tinyformer"][i]
    _, a0, b0, c0 = data["baseline_sfz"][i]
    print(f"ep{i:2d}: tiny AP50={a:.4f} AP75={b:.4f} mAP={c:.4f} | base AP50={a0:.4f} mAP={c0:.4f} | dAP50={a-a0:+.4f} dmAP={c-c0:+.4f}")

print("\n=== same-epoch best-of-three comparison at latest common epoch ===")
common = min(len(data["d1_sch1"]), len(data["d1_sch2"]), len(data["d2_tinyformer"]))
i = common - 1
print("epoch", i, {k: data[k][i][1:] for k in ("d1_sch1", "d1_sch2", "d2_tinyformer", "baseline_sfz")})
