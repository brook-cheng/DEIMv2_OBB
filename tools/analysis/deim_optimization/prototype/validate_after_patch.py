from __future__ import annotations

import math
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

ROOT = Path("/mnt/d/cx/thired/deimv2_daod")
sys.path.insert(0, str(ROOT))
from engine.deim.obb_geometry import (  # noqa: E402
    affine_obb, inverse_obb_to_source, proper_rect_fit, xywhr_to_xyxyxyxy, xyxyxyxy_to_xywhr,
)
from engine.data.transforms.obb_transforms import OBBResize  # noqa: E402

DATA = Path("/mnt/d/project_data/model_test/deimv2_obb_train_data/jyz")
DST = 1280.0


def poly_area(p):
    x, y = p[:, 0], p[:, 1]
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2.0)


def iou(a, b):
    aa, ab = poly_area(a), poly_area(b)
    if aa <= 0 or ab <= 0:
        return 0.0
    inter, _ = cv2.intersectConvexConvex(np.asarray(a, np.float32), np.asarray(b, np.float32))
    return float(inter) / (aa + ab - float(inter))


def labels_of(lp, w, h):
    out = []
    for ln in lp.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = ln.split()
        if len(parts) < 9:
            continue
        v = [float(x) for x in parts[1:9]]
        out.append(np.array([[v[0] * w, v[1] * h], [v[2] * w, v[3] * h],
                             [v[4] * w, v[5] * h], [v[6] * w, v[7] * h]]))
    return out


def main():
    # ---- 1) full-val forward/inverse geometry ----
    fwd, oracle = [], []
    checked = 0
    for lp in sorted((DATA / "labels" / "val").glob("*.txt")):
        cands = list((DATA / "images" / "val").glob(lp.stem + ".*"))
        if not cands:
            continue
        with Image.open(cands[0]) as im:
            w, h = im.size
        sx, sy = DST / w, DST / h
        for srcq in labels_of(lp, w, h):
            box = xyxyxyxy_to_xywhr(torch.tensor(srcq[None, ...], dtype=torch.float64))
            net = affine_obb(box, sx=sx, sy=sy)
            netq = xywhr_to_xyxyxyxy(net)[0].numpy()
            exact = srcq.copy(); exact[:, 0] *= sx; exact[:, 1] *= sy
            fwd.append(iou(netq, exact))
            inv = inverse_obb_to_source(net, w, h, DST, DST)
            invq = xywhr_to_xyxyxyxy(inv)[0].numpy()
            oracle.append(iou(invq, srcq))
            checked += 1
    fwd = np.array(fwd); oracle = np.array(oracle)
    print(f"[full-val GT] n={checked}")
    print(f"  forward fit vs exact quad: median={np.median(fwd):.4f} below0.5={100*(fwd<0.5).mean():.2f}%")
    print(f"  robust forward+inverse oracle vs source: median={np.median(oracle):.4f} "
          f"below0.5={100*(oracle<0.5).mean():.2f}%")

    # ---- 2) actual OBBResize vs affine_obb on a sample ----
    ip = sorted((DATA / "images" / "val").glob("*.JPG"))[0]
    lp = DATA / "labels" / "val" / (ip.stem + ".txt")
    with Image.open(ip) as im:
        im = im.convert("RGB"); w, h = im.size
    quads = labels_of(lp, w, h)
    boxes = xyxyxyxy_to_xywhr(torch.tensor(np.stack(quads)[None, ...] if False else np.stack(quads), dtype=torch.float64))
    # xyxyxyxy_to_xywhr expects (...,4,2); np.stack gives (N,4,2)
    tgt = {"boxes": boxes.clone(), "labels": torch.zeros(len(boxes), dtype=torch.long)}
    _, out_tgt, _ = OBBResize([int(DST), int(DST)])((im, tgt, None))
    ref = affine_obb(boxes, sx=DST / w, sy=DST / h)
    diff = (out_tgt["boxes"] - ref).abs().max().item()
    print(f"[OBBResize] sample boxes={len(boxes)} max|resize-affine_obb|={diff:.3e}")

    # ---- 3) inverse_obb_to_source == eval D2c mapping on random boxes ----
    torch.manual_seed(0)
    net = torch.zeros(200, 5, dtype=torch.float64)
    net[:, 0] = torch.rand(200) * DST
    net[:, 1] = torch.rand(200) * DST
    net[:, 2] = 20 + torch.rand(200) * 300
    net[:, 3] = 10 + torch.rand(200) * 150
    net[:, 4] = torch.rand(200) * math.pi
    inv = inverse_obb_to_source(net, w, h, DST, DST)
    # manual: corners -> inverse scale -> proper fit
    q = xywhr_to_xyxyxyxy(net).clone()
    q[..., 0] *= w / DST
    q[..., 1] *= h / DST
    ref2 = proper_rect_fit(q)
    print(f"[inverse mapping] max|impl-ref|={ (inv-ref2).abs().max().item():.3e}")


if __name__ == "__main__":
    main()
