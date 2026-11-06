#!/usr/bin/env python3
"""One concrete worked example for plain-language explanation of plan D."""
from pathlib import Path as _Path
_PROJ = _Path(__file__).resolve().parents[4]
OUT_ROOT = _PROJ / 'out' / 'deim_optimization' / 'stage1'
import math, sys
from pathlib import Path
import cv2
import numpy as np
import torch

PROD = Path("/mnt/d/cx/projects/01_DigitalSurveryCv2D/code/dl_momvc_v2/third_party/deimv2_obb")
sys.path.insert(0, str(PROD))
from engine.deim.obb_geometry import affine_obb, xywhr_to_xyxyxyxy, xyxyxyxy_to_xywhr  # noqa: E402

DST = 1280
w_src, h_src = 1428, 3000
sx, sy = DST / w_src, DST / h_src
w_obj, h_obj, deg = 160.0, 80.0, 45.0
src = torch.tensor([[w_src / 2, h_src / 2, w_obj, h_obj, math.radians(deg)]], dtype=torch.float64)
src_poly = xywhr_to_xyxyxyxy(src)[0].numpy()

net = affine_obb(src, sx=sx, sy=sy)
net_poly = xywhr_to_xyxyxyxy(net)[0].numpy()
target = net_poly.copy(); target[:, 0] /= sx; target[:, 1] /= sy  # strict inverse parallelogram

cur = net.clone()
cur[:, 0] *= w_src / DST; cur[:, 1] *= h_src / DST
cur[:, 2] *= w_src / DST; cur[:, 3] *= h_src / DST
cur_poly = xywhr_to_xyxyxyxy(cur)[0].numpy()

cand = xyxyxyxy_to_xywhr(torch.tensor(target[None, ...], dtype=torch.float64))
cand_poly = xywhr_to_xyxyxyxy(cand)[0].numpy()

def iou(a, b):
    aa = cv2.contourArea(a.astype(np.float32)); ab = cv2.contourArea(b.astype(np.float32))
    inter, _ = cv2.intersectConvexConvex(a.astype(np.float32), b.astype(np.float32))
    return float(inter) / (aa + ab - float(inter))

def ang(box): return math.degrees(float(box[0, 4]))

print(f"source image {w_src}x{h_src}, anisotropy={max(sx/sy,sy/sx):.2f}")
print(f"source OBB: center=({w_src/2:.0f},{h_src/2:.0f}) w=160 h=80 angle={deg} deg")
print(f"net OBB after training resize: w={float(net[0,2]):.1f} h={float(net[0,3]):.1f} "
      f"angle={ang(net):.1f} deg")
print(f"current map: w={float(cur[0,2]):.1f} h={float(cur[0,3]):.1f} angle={ang(cur):.1f} deg")
print(f"candidate map: w={float(cand[0,2]):.1f} h={float(cand[0,3]):.1f} angle={ang(cand):.1f} deg")
print(f"IoU current vs source      = {iou(cur_poly, src_poly):.3f}")
print(f"IoU candidate vs source    = {iou(cand_poly, src_poly):.3f}")
print(f"IoU current vs strict-inv  = {iou(cur_poly, target):.3f}")
print(f"IoU candidate vs strict-inv= {iou(cand_poly, target):.3f}")
print(f"IoU strict-inv vs source   = {iou(target, src_poly):.3f}  (forward/resize representation ceiling)")
