"""Manually parse TensorBoard event file for wall_time range (no TF needed)."""
import struct
from pathlib import Path

try:
    from tensorboard.compat.proto import event_pb2
    HAVE = True
except Exception as e:
    print("no tensorboard proto:", e)
    HAVE = False

ROOT = Path("/mnt/d/cx/thired/deimv2_daod/outputs/dota15_sp_ft_rep3/summary")
p = max(ROOT.glob("events.out.tfevents.*"), key=lambda x: x.stat().st_size)
data = p.read_bytes()
print("file:", p.name, "size:", len(data))

if HAVE:
    walls, steps = [], []
    i = 0
    while i + 12 <= len(data):
        # header: uint64 crc (skipped), uint32 length
        n = struct.unpack("<I", data[i + 8:i + 12])[0]
        i += 12
        if n == 0 or i + n > len(data):
            break
        payload = data[i:i + n]
        i += n + 4  # trailing crc
        try:
            ev = event_pb2.Event.FromString(payload)
            if ev.HasField("wall_time"):
                walls.append(ev.wall_time)
            if ev.HasField("step"):
                steps.append(ev.step)
        except Exception:
            pass
    print("events parsed:", len(walls))
    if walls:
        import datetime
        lo, hi = min(walls), max(walls)
        print("wall range:", datetime.datetime.fromtimestamp(lo), "->", datetime.datetime.fromtimestamp(hi))
        print(f"duration: {(hi - lo)/3600:.2f} h  ({(hi - lo)/60:.1f} min)")
        print("step range:", min(steps), "->", max(steps))
