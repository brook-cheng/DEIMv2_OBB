from pathlib import Path as _Path
_PROJ = _Path(__file__).resolve().parents[4]
OUT_ROOT = _PROJ / 'out' / 'deim_optimization' / 'stage2'
import sys, json, math
from pathlib import Path
import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
DATA = Path("/mnt/d/project_data/model_test/deimv2_obb_train_data/jyz")
GEOM = Path("/mnt/d/cx/projects/01_DigitalSurveryCv2D/code/dl_momvc_v2/third_party/deimv2_obb")
sys.path.insert(0, str(GEOM))
from engine.deim.obb_geometry import xywhr_to_xyxyxyxy, xyxyxyxy_to_xywhr

DST = 1280
# take 5 files, list boxes, compare validity computed two ways + rectangle-ness on source
n_invalid_a = 0; n_invalid_b = 0; n = 0; n_rect = 0
for lp in sorted((DATA / "labels/val").glob("*.txt"))[:40]:
    cands = list((DATA / "images/val").glob(lp.stem + ".*"))
    if not cands:
        continue
    with Image.open(cands[0]) as im:
        w, h = im.size
    sx, sy = DST / w, DST / h
    for ln in lp.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = ln.split()
        if len(parts) < 9:
            continue
        v = [float(x) for x in parts[1:9]]
        src = np.array([[v[0]*w, v[1]*h], [v[2]*w, v[3]*h], [v[4]*w, v[5]*h], [v[6]*w, v[7]*h]])
        e01 = src[1]-src[0]; e03 = src[3]-src[0]
        cosang = (e01*e03).sum()/(np.linalg.norm(e01)*np.linalg.norm(e03)+1e-12)
        if abs(cosang) < 1e-3:
            n_rect += 1
        net = src.copy(); net[:, 0] *= sx; net[:, 1] *= sy
        d = np.linalg.norm(net - net[0], axis=1)
        order = np.argsort(d)
        va = set(int(x) for x in order[1:3]) == {1, 3}
        # way B (vectorized style)
        orderb = np.argsort(d[None, :], axis=1)[0]
        vb = set(int(x) for x in orderb[1:3]) == {1, 3}
        n += 1
        n_invalid_a += int(not va)
        n_invalid_b += int(not vb)
        if va != vb:
            print("MISMATCH", net, order, orderb)
print(f"boxes={n} rect_source={n_rect} invalid_a={n_invalid_a} invalid_b={n_invalid_b}")
