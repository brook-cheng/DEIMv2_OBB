"""Evidence for the ORIGINAL DOTA-v1.5 model training duration.

Sources:
  1. summary/*.json log lines: epoch range (no timestamps in the file itself)
  2. TensorBoard event filenames: events.out.tfevents.<UNIX_TS>.<host>.<pid>
     -> gives start/stop instants of each training segment
  3. file mtimes of checkpoints / event files
"""
import datetime
import json
import re
from pathlib import Path

ROOT = Path("/mnt/d/cx/thired/deimv2_daod/outputs/dota15_sp_ft_rep3")
log = ROOT / "log.txt"
lines = log.read_text(encoding="utf-8", errors="ignore").splitlines()
epochs = []
for ln in lines:
    try:
        d = json.loads(ln)
    except Exception:
        continue
    if "epoch" in d:
        epochs.append(int(d["epoch"]))
print("log lines:", len(lines), "parsed epochs:", len(epochs))
if epochs:
    print("epoch range:", min(epochs), "->", max(epochs), "unique:", len(set(epochs)))

print("\n=== TensorBoard event files (filename timestamp = start of that run) ===")
for p in sorted((ROOT / "summary").glob("events.out.tfevents.*")):
    m = re.match(r"events\.out\.tfevents\.(\d+)\.(\S+?)\.(\d+)\.(\d+)", p.name)
    if m:
        ts = int(m.group(1))
        dt = datetime.datetime.fromtimestamp(ts)
        mt = datetime.datetime.fromtimestamp(p.stat().st_mtime)
        print(f"  {p.name}")
        print(f"    start(ts)={dt}  file_mtime={mt}  size={p.stat().st_size:,}")

print("\n=== checkpoint mtimes ===")
for p in sorted(ROOT.glob("*.pth")):
    print(f"  {p.name}: {datetime.datetime.fromtimestamp(p.stat().st_mtime)}")
