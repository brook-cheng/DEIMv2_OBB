from pathlib import Path as _Path
_PROJ = _Path(__file__).resolve().parents[4]
OUT_ROOT = _PROJ / 'out' / 'deim_optimization' / 'stage2'
import sys
from pathlib import Path
import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
DATA = Path("/mnt/d/project_data/model_test/deimv2_obb_train_data/jyz")
GEOM = Path("/mnt/d/cx/projects/01_DigitalSurveryCv2D/code/dl_momvc_v2/third_party/deimv2_obb")
sys.path.insert(0, str(GEOM))
from engine.deim.obb_geometry import xywhr_to_xyxyxyxy, xyxyxyxy_to_xywhr
from engine.data.transforms.obb_transforms import OBBResize

ip = sorted((DATA / "images/val").glob("*.JPG"))[0]
lp = DATA / "labels/val" / (ip.stem + ".txt")
im = Image.open(ip).convert("RGB"); w, h = im.size
polys = []
for ln in lp.read_text(encoding="utf-8", errors="ignore").splitlines():
    parts = ln.split()
    if len(parts) < 9:
        continue
    v = [float(x) for x in parts[1:9]]
    polys.append(np.array([[v[0]*w, v[1]*h], [v[2]*w, v[3]*h], [v[4]*w, v[5]*h], [v[6]*w, v[7]*h]]))
polys = np.stack(polys)
print("polys shape", polys.shape)
box5 = xyxyxyxy_to_xywhr(torch.tensor(polys[None, ...], dtype=torch.float64))[0]
print("box5", box5.shape, box5[0])
tgt = {"boxes": box5.clone(), "labels": torch.zeros(len(box5), dtype=torch.long)}
_, out_tgt, _ = OBBResize([1280, 1280])((im, tgt, None))
print("out boxes", out_tgt["boxes"].shape)
c = xywhr_to_xyxyxyxy(out_tgt["boxes"])
print("corner tensor", c.shape)
fitted = c[0].numpy()
print("fitted[0]", fitted.shape)
