"""Analyze late-stage convergence of completed small_cls6 runs from training logs on 168."""
import re
import statistics
from pathlib import Path

REPO = Path("/home/cx/cx_dir/projects/model_research/deimv2_daod")
runs = {
    "baseline_sfz": "dota15_cls6_s_fz",
    "d1_sch1": "dota15_cls6_s_fz_d1_sch1",
    "d1_sch2": "dota15_cls6_s_fz_d1_sch2",
    "d2_tinyformer": "dota15_cls6_s_fz_d2_tinyformer",
}
pat = re.compile(r"Validation Summary \(OBB\)[\s\S]{0,200}?AP @ IoU=0\.50\s*=\s*([0-9.]+)[\s\S]{0,80}?AP @ IoU=0\.75\s*=\s*([0-9.]+)[\s\S]{0,80}?mAP@0\.5:0\.95\s*=\s*([0-9.]+)")
lrpat = re.compile(r"Epoch (\d+):.*?lr=([0-9.eE+-]+)")

for name, d in runs.items():
    p = REPO / "outputs" / d / "train.log"
    text = p.read_text(errors="ignore").replace("\r", "\n")
    rows = [(i, float(a), float(b), float(c)) for i, (a, b, c) in
            enumerate(pat.findall(text))]
    maps = [r[3] for r in rows]
    best_i = max(range(len(rows)), key=lambda i: maps[i])
    last = rows[-1]
    tail = rows[-10:]
    tm = [r[3] for r in tail]
    print(f"\n=== {name} (n_val={len(rows)}) ===")
    print(f"best: ep{best_i} AP50/AP75/mAP={rows[best_i][1]:.4f}/{rows[best_i][2]:.4f}/{rows[best_i][3]:.4f}; "
          f"last: ep{last[0]} {last[1]:.4f}/{last[2]:.4f}/{last[3]:.4f}")
    print(f"last-10 mAP: mean={statistics.mean(tm):.4f} std={statistics.pstdev(tm):.4f} "
          f"min={min(tm):.4f} max={max(tm):.4f} range={max(tm)-min(tm):.4f}pp")
    print("ep40..49 AP50/mAP: " + " | ".join(f"{r[1]:.4f}/{r[3]:.4f}" for r in rows[-10:]))
    # first epoch within 0.5pp of best mAP
    near = next(i for i, r in enumerate(rows) if rows[best_i][3] - r[3] <= 0.005)
    print(f"first epoch within 0.5pp of best mAP: ep{near}; best-last gap={rows[best_i][3]-last[3]:+.4f}")
    lrs = [(int(e), float(v)) for e, v in lrpat.findall(text)]
    if lrs:
        last_ep = last[0]
        vals = [v for e, v in lrs if e == last_ep]
        print(f"lr(backbone log) at last epoch: {vals[-1] if vals else 'n/a'} (initial backbone grp 1e-5; lr_gamma=0.5 -> min 5e-6)")
