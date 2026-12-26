import json
from pathlib import Path
BASE = Path("/mnt/d/cx/thired/deimv2_daod/out/dota_study/ablation_logs")
for d in sorted(BASE.iterdir()):
    p = d / "log.txt"
    rows = [json.loads(l) for l in p.read_text(encoding="utf-8", errors="ignore").splitlines() if l.strip().startswith("{")]
    if not rows:
        print(d.name, "no rows"); continue
    keys = list(rows[0].keys())
    interesting = [k for k in keys if k in ("epoch", "train_lr", "train_loss", "test_AP50", "test_AP75", "test_mAP50_95", "test_mAP", "test_precision", "test_recall", "test_f1", "test_seen")]
    print(d.name)
    print("  n_rows", len(rows), "epochs", rows[0].get("epoch"), "->", rows[-1].get("epoch"))
    print("  fields:", {k: (round(rows[-1][k], 5) if isinstance(rows[-1][k], (int, float)) else rows[-1][k]) for k in interesting})
    print("  total keys", len(keys), "sample left keys:", [k for k in keys if k.startswith(("test_", "train_"))][:6])
