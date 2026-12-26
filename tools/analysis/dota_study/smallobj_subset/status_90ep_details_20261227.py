import json
from pathlib import Path
REPO = Path("/home/cx/cx_dir/projects/model_research/deimv2_daod")
runs = [
    ("baseline", "dota15_cls6_s_fz_90ep"),
    ("d1_sch2", "dota15_cls6_s_fz_d1_sch2_90ep"),
    ("d2_tinyformer", "dota15_cls6_s_fz_d2_tinyformer_90ep"),
    ("d3_qrefiner", "dota15_cls6_s_fz_d3_qrefiner_90ep"),
    ("d2_redhf", "dota15_cls6_s_fz_d2_redhf_90ep"),
    ("d1_sch1", "dota15_cls6_s_fz_d1_sch1_90ep"),
]
for name, d in runs:
    p = REPO / "outputs" / d / "log.txt"
    if not p.exists():
        print(f"{name}: no log.txt (not started)")
        continue
    rows = [json.loads(l) for l in p.read_text(errors="ignore").splitlines() if l.strip().startswith("{")]
    if not rows:
        print(f"{name}: empty log.txt"); continue
    maps = [r.get("test_mAP50_95", 0) * 100 for r in rows]
    best_i = max(range(len(rows)), key=lambda i: maps[i])
    last = rows[-1]
    print(f"{name}: n_val={len(rows)} last_ep={last.get('epoch')} AP50={last.get('test_AP50',0)*100:.2f} AP75={last.get('test_AP75',0)*100:.2f} mAP={maps[-1]:.2f} seen={last.get('test_seen')} | best ep{rows[best_i].get('epoch')}: mAP={maps[best_i]:.2f} AP50={rows[best_i].get('test_AP50',0)*100:.2f}")
    tail = "; ".join(f"e{r.get('epoch')}:{r.get('test_mAP50_95',0)*100:.2f}" for r in rows[-5:])
    print("  last5 mAP:", tail)
