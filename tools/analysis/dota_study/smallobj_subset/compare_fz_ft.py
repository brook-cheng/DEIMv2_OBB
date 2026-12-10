#!/bin/bash
source /home/cx/miniconda3/etc/profile.d/conda.sh
conda activate deimv2
python - <<'PY'
import json
from pathlib import Path
D = Path("/home/cx/cx_dir/projects/model_research/deimv2_daod/out/dota_study/q_supplement")
models = {"ft": "cls6_only6", "fz": "cls6_fz", "full": "cls6_fullcls"}
datas = {}
for k, n in models.items():
    datas[k] = json.loads((D / f"ap_{n}_sixbins.json").read_text())
print("=== overall ===")
for k in models:
    o = datas[k]["overall"]
    print(f"  {k:5s} AP50={o['AP50']:.4f} AP75={o['AP75']:.4f} mAP50_95={o['mAP50_95']:.4f}")
print("\n=== by size: AP50 (ft / fz / full) ===")
for lab in datas["ft"]["labels"]:
    vals = {k: datas[k]["by_size"][lab]["mAP50"] for k in models}
    print(f"  {lab:10s} ft={vals['ft']:.4f} fz={vals['fz']:.4f} full={vals['full']:.4f} "
          f"fz-ft={vals['fz']-vals['ft']:+.4f}")
PY
