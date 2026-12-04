"""Find training-duration evidence in the original DOTA-v1.5 training log."""
import re
from pathlib import Path

for root in (Path("/mnt/d/cx/thired/deimv2_daod"),
             Path("/mnt/disk8t/cx_dir/projects/deimv2_daod")):
    p = root / "outputs/dota15_sp_ft_rep3/log.txt"
    if not p.exists():
        continue
    print("=== FILE:", p, "===")
    lines = p.read_text(encoding="utf-8", errors="ignore").splitlines()
    print("total lines:", len(lines))
    # timestamp / duration patterns
    pats = [r"Training time", r"train time", r"elapsed", r"duration",
            r"\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}", r"\[\d{4}-\d{2}-\d{2}",
            r"epoch\s*\d+", r"Epoch\s*\d+"]
    hits = []
    for i, ln in enumerate(lines):
        if any(re.search(pat, ln, re.I) for pat in pats):
            hits.append((i, ln.strip()))
    print("matched lines:", len(hits))
    for i, ln in hits[:15]:
        print(f"  L{i}: {ln[:150]}")
    print("  ... last 10 hits:")
    for i, ln in hits[-10:]:
        print(f"  L{i}: {ln[:150]}")
    print("=== head ===")
    for ln in lines[:5]:
        print("  ", ln[:150])
    print("=== tail ===")
    for ln in lines[-5:]:
        print("  ", ln[:150])
