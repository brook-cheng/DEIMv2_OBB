#!/bin/bash
sshpass -p 'cx123456' ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  -o ConnectTimeout=15 cx@192.168.1.168 '
source /home/cx/miniconda3/etc/profile.d/conda.sh
conda activate deimv2
python - <<PY
from pathlib import Path
import datetime, json
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
REPO=Path("/home/cx/cx_dir/projects/model_research/deimv2_daod")
for name in ("dota15_cls6","dota15_cls6_sp_fz"):
    d=REPO/"outputs"/name/"summary"
    files=sorted(d.glob("events.out.tfevents.*"), key=lambda p:p.stat().st_size, reverse=True)
    p=files[0]
    try:
        ea=EventAccumulator(str(p), size_guidance={"scalars":100000}); ea.Reload()
        tags=ea.Tags().get("scalars",[])
        tag=next((t for t in tags if "mAP50_95" in t), tags[0] if tags else None)
        evs=sorted((e.step,e.wall_time) for e in ea.Scalars(tag))
        if evs:
            lo,hi=evs[0][1],evs[-1][1]
            gaps=[b[1]-a[1] for a,b in zip(evs,evs[1:]) if 0<b[1]-a[1]<7200]
            gaps.sort()
            print(name, "tag:",tag,"n:",len(evs))
            print("  start:",datetime.datetime.fromtimestamp(lo),"end:",datetime.datetime.fromtimestamp(hi))
            print("  total_h: %.2f"%((hi-lo)/3600), "epochs:",len(evs))
            if gaps: print("  median_epoch_min: %.1f"%(gaps[len(gaps)//2]/60))
    except Exception as e:
        print(name,"ERR",str(e)[:100])
PY
echo "=== fz log launch lines (GPU count / batch) ==="
grep -nE "nproc_per_node|world_size|Rank|rank|batch_size|Use.*GPU|DataParallel|DDP" /home/cx/cx_dir/projects/model_research/deimv2_daod/outputs/dota15_cls6_sp_fz/train.log 2>/dev/null | head -15 | cut -c1-150
'
