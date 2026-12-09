#!/bin/bash
source /home/cx/miniconda3/etc/profile.d/conda.sh
conda activate deimv2
python - <<'PY'
import json
from pathlib import Path
D = Path("/home/cx/cx_dir/projects/model_research/deimv2_daod/out/dota_study/q_supplement")
for n in ("cls6_fullcls", "cls6_only6"):
    d = json.loads((D / f"ap_{n}_sixbins.json").read_text())
    print("===", n, "===")
    print("checkpoint:", d["checkpoint"])
    print("overall:", {k: round(d["overall"][k], 4) for k in ("AP50", "AP75", "mAP50_95")})
    for lab in d["labels"]:
        s = d["by_size"][lab]
        print(f"  {lab:10s} n={s['n_gt']:6d} AP50={s['mAP50']:.4f} AP75={s['mAP75']:.4f} mAP50_95={s['mAP50_95']:.4f}")
PY
