"""Summarize the recovered initial training duration."""
from pathlib import Path
import datetime
ROOT = Path("/mnt/disk8t/cx_dir/projects/deimv2_daod/outputs/dota15_sp_ft_rep3/summary")
p = max(ROOT.glob("events.out.tfevents.*"), key=lambda x: x.stat().st_size)
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
ea = EventAccumulator(str(p), size_guidance={'scalars': 100000})
ea.Reload()
evs = sorted((e.step, e.wall_time) for e in ea.Scalars('Test/AP50'))
t0, t1 = evs[0][1], evs[-1][1]
n = len(evs) - 1  # intervals
avg = (t1 - t0) / n
print(f"epochs: {len(evs)} (steps 0..{evs[-1][0]})")
print(f"start: {datetime.datetime.fromtimestamp(t0)}")
print(f"end:   {datetime.datetime.fromtimestamp(t1)}")
print(f"total: {(t1-t0)/3600:.2f} h = {(t1-t0)/86400:.2f} days")
print(f"avg per epoch: {avg/60:.1f} min ({avg:.0f}s)")
# head-only comparison
print("\nhead-only (bs8, 10 epochs): 2h26m = 146 min total, 14.6 min/epoch")
print(f"ratio per-epoch: {avg/60/14.6:.1f}x  (initial bs2 full-param vs head-only bs8)")
