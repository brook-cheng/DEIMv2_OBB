"""Find the contiguous training window from the 200 epoch wall_times."""
from pathlib import Path
import datetime
ROOT = Path("/mnt/disk8t/cx_dir/projects/deimv2_daod/outputs/dota15_sp_ft_rep3/summary")
p = max(ROOT.glob("events.out.tfevents.*"), key=lambda x: x.stat().st_size)
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
ea = EventAccumulator(str(p), size_guidance={'scalars': 100000})
ea.Reload()
evs = ea.Scalars('Test/AP50')  # one event per epoch, steps 0..199
rows = sorted((e.step, e.wall_time) for e in evs)
gaps = []
for (s0, t0), (s1, t1) in zip(rows, rows[1:]):
    gaps.append((t1 - t0, s0, s1))
gaps.sort(reverse=True)
print("=== largest gaps between consecutive epochs (seconds, from_step, to_step) ===")
for g, a, b in gaps[:10]:
    print(f"  {g/3600:8.2f} h  step {a}->{b}   {datetime.datetime.fromtimestamp(rows[a][1])} -> {datetime.datetime.fromtimestamp(rows[b][1])}")
print("\n=== per-epoch time stats (excluding gaps > 1h) ===")
short = [g for g in gaps if g[0] < 3600]
vals = sorted(g[0] for g in short)
print(f"  epochs with gap<1h: {len(vals)}")
if vals:
    print(f"  min={vals[0]/60:.1f}min median={vals[len(vals)//2]/60:.1f}min max={vals[-1]/60:.1f}min")
    print(f"  sum of short gaps = {sum(vals)/3600:.2f}h")
print("\n=== first 5 and last 5 epoch timestamps ===")
for s, t in rows[:5] + rows[-5:]:
    print(f"  step {s:3d}: {datetime.datetime.fromtimestamp(t)}")
