import json
from pathlib import Path
base = Path("/mnt/d/cx/thired/deimv2_daod/out/dota_study/ablation_logs")
for d in sorted(base.iterdir()):
    p = d / "log.txt"
    if not p.exists():
        continue
    rows = [json.loads(l) for l in p.read_text(errors="ignore").splitlines() if l.strip().startswith("{")]
    lrs = [r.get("train_lr") for r in rows]
    seen = sorted({r.get("test_seen") for r in rows})
    print(d.name, "n", len(rows), "seen", seen)
    print("  lr[0], lr[ep25], lr[-1]:", lrs[0], lrs[min(len(lrs)-1, 25)], lrs[-1])
    print("  lr every5:", [round(v, 10) if isinstance(v, (int, float)) else v for v in lrs[::5]])
