"""Inspect raw bytes of the TB event file and try alternate parsers."""
import struct
from pathlib import Path
ROOT = Path("/mnt/d/cx/thired/deimv2_daod/outputs/dota15_sp_ft_rep3/summary")
p = max(ROOT.glob("events.out.tfevents.*"), key=lambda x: x.stat().st_size)
data = p.read_bytes()
print("first 40 bytes hex:", data[:40].hex())
n = struct.unpack("<I", data[8:12])[0] if len(data) >= 12 else -1
print("first record length:", n, "file size:", len(data))

# try google.protobuf with event proto from tensorboard package discovered differently
import importlib
for mod in ("tensorboard.compat.proto.event_pb2", "tensorflow.core.util.event_pb2"):
    try:
        m = importlib.import_module(mod)
        print("FOUND", mod)
        Event = m.Event
        walls, steps = [], []
        i = 0
        while i + 12 <= len(data):
            n = struct.unpack("<I", data[i+8:i+12])[0]
            i += 12
            if n == 0 or i + n > len(data):
                break
            try:
                ev = Event.FromString(data[i:i+n])
                if ev.HasField("wall_time"): walls.append(ev.wall_time)
                if ev.HasField("step"): steps.append(ev.step)
            except Exception:
                pass
            i += n + 4
        print("parsed walls:", len(walls))
        if walls:
            import datetime
            lo, hi = min(walls), max(walls)
            print("range:", datetime.datetime.fromtimestamp(lo), "->", datetime.datetime.fromtimestamp(hi))
            print(f"duration {(hi-lo)/3600:.2f}h")
            print("steps:", min(steps), max(steps))
        break
    except Exception as e:
        print("fail", mod, str(e)[:80])
