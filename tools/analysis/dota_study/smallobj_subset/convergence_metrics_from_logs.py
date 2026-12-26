"""Quantitative late-stage convergence diagnostics from per-epoch log.txt."""
import json
from pathlib import Path
import numpy as np

BASE = Path("/mnt/d/cx/thired/deimv2_daod/out/dota_study/ablation_logs")
RUNS = ["dota15_cls6_s_fz", "dota15_cls6_s_fz_d1_sch1", "dota15_cls6_s_fz_d1_sch2",
        "dota15_cls6_s_fz_d2_tinyformer", "dota15_cls6_s_fz_d2_redhf", "dota15_cls6_s_fz_d3_qrefiner"]
SHORT = {"dota15_cls6_s_fz": "baseline", "dota15_cls6_s_fz_d1_sch1": "d1_sch1",
         "dota15_cls6_s_fz_d1_sch2": "d1_sch2", "dota15_cls6_s_fz_d2_tinyformer": "tinyformer",
         "dota15_cls6_s_fz_d2_redhf": "redhf", "dota15_cls6_s_fz_d3_qrefiner": "qrefiner"}

for name in RUNS:
    rows = [json.loads(l) for l in (BASE / name / "log.txt").read_text(errors="ignore").splitlines() if l.strip().startswith("{")]
    if not rows:
        continue
    ep = np.array([r["epoch"] for r in rows])
    m = np.array([r["test_mAP50_95"] for r in rows]) * 100
    ap50 = np.array([r["test_AP50"] for r in rows]) * 100
    seen = rows[-1].get("test_seen")
    best_i = int(np.argmax(m))
    print(f"\n=== {SHORT[name]} (n={len(rows)}, epochs {ep[0]}-{ep[-1]}, test_seen={seen}) ===")
    print(f"best ep{ep[best_i]}: mAP={m[best_i]:.3f}, AP50={ap50[best_i]:.3f}; last: mAP={m[-1]:.3f} AP50={ap50[-1]:.3f}")
    top = np.argsort(m)[-5:][::-1]
    print("top5 epochs:", [(int(ep[i]), round(float(m[i]), 3)) for i in top])
    # last values & 5-epoch centered/trailing means
    for e in [20, 30, 35, 40, 45, 46, 47, 48, 49]:
        if e in set(ep.tolist()):
            i = int(np.where(ep == e)[0][0])
            lo = max(0, i - 4)
            print(f"  ep{e:2d}: mAP={m[i]:.3f} AP50={ap50[i]:.3f} trailing5_mean={m[lo:i+1].mean():.3f}")
    # slopes (pp/epoch)
    for w in (5, 10, 15, 20):
        if len(m) >= w:
            x = np.arange(w, dtype=float)
            y = m[-w:]
            slope = np.polyfit(x, y, 1)[0]
            print(f"  OLS slope last {w}ep: {slope:+.4f} pp/epoch  (total {slope*w:+.3f} pp over window)")
    # smoothed (rolling 5 trailing) slope last 10
    if len(m) >= 14:
        sm = np.convolve(m, np.ones(5) / 5, mode="valid")  # index j corresponds to epochs ending at j+4
        sl = np.polyfit(np.arange(10), sm[-10:], 1)[0]
        print(f"  trailing5-smoothed OLS slope over last 10 smoothed points: {sl:+.4f} pp/epoch")
    # best-so-far improvements in last 20 epochs
    bsf = np.maximum.accumulate(m)
    improve = [(int(ep[i]), round(float(m[i] - bsf[i - 1]), 3)) for i in range(1, len(m)) if m[i] > bsf[i - 1] and i >= len(m) - 20]
    print("last-20 new-best events (epoch, +pp over prev best):", improve)
