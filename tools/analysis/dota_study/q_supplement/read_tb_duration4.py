"""Use tensorboard's EventAccumulator directly (TF not required)."""
from pathlib import Path
import datetime
ROOT = Path("/mnt/disk8t/cx_dir/projects/deimv2_daod/outputs/dota15_sp_ft_rep3/summary")
p = max(ROOT.glob("events.out.tfevents.*"), key=lambda x: x.stat().st_size)
print("file:", p.name, p.stat().st_size)
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
ea = EventAccumulator(str(p), size_guidance={'scalars': 100000})
ea.Reload()
tags = ea.Tags().get('scalars', [])
print('scalar tags:', tags[:8], '... total', len(tags))
for tag in tags:
    evs = ea.Scalars(tag)
    if len(evs) > 5:
        lo, hi = evs[0].wall_time, evs[-1].wall_time
        steps = [e.step for e in evs]
        print(f"tag={tag}  n={len(evs)} steps {min(steps)}..{max(steps)}")
        print(f"  wall {datetime.datetime.fromtimestamp(lo)} -> {datetime.datetime.fromtimestamp(hi)}")
        print(f"  duration {(hi-lo)/3600:.2f} h ({(hi-lo)/60:.1f} min)")
        break
