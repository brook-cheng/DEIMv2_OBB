"""Read TensorBoard event wall_time to recover per-epoch training duration.

The largest event file (1MB) should contain the full 200-epoch training scalars.
Each scalar event has a wall_time; consecutive epoch steps give real duration.
"""
import struct
from pathlib import Path
try:
    from tensorflow.python.summary.event_accumulator import EventAccumulator
    HAVE_TF = True
except Exception:
    HAVE_TF = False
print("TF available:", HAVE_TF)

# event file format: 8-byte header crc, 4-byte length, 4-byte crc, payload(Event proto)
# minimal parse: scan for wall_time (field 1, double) and step (field 2, int64) via raw
# Instead use tensorboard if available, else manual crc-skipping parse with protobuf
ROOT = Path("/mnt/d/cx/thired/deimv2_daod/outputs/dota15_sp_ft_rep3/summary")
p = max(ROOT.glob("events.out.tfevents.*"), key=lambda x: x.stat().st_size)
print("event file:", p.name, p.stat().st_size)

if HAVE_TF:
    ea = EventAccumulator(str(p))
    ea.Reload()
    print("tags:", ea.Tags().get("scalars", [])[:10])
    for tag in ea.Tags().get("scalars", [])[:3]:
        evs = ea.Scalars(tag)
        if evs:
            print(f"tag={tag} n={len(evs)} first_wall={evs[0].wall_time} last_wall={evs[-1].wall_time}")
            print(f"  duration_h={(evs[-1].wall_time - evs[0].wall_time)/3600:.2f}")
            break
else:
    print("no TF; need manual parse")
