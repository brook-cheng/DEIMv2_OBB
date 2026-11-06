#!/usr/bin/env python3
"""Validate that Stage-1 geometry model matches the ACTUAL repo code.

1) OBBResize: synthetic PIL image + boxes -> compare to affine_obb(sx,sy).
2) PostProcessor(box_mode='obb'): synthetic normalized outputs -> compare to
   cx/w*W/1280, cy/h*H/1280, theta kept.

No model weight is loaded; only geometry/transform modules are imported.
"""
from __future__ import annotations
from pathlib import Path as _Path
_PROJ = _Path(__file__).resolve().parents[4]
OUT_ROOT = _PROJ / 'out' / 'deim_optimization' / 'stage1'

import json
import sys
from pathlib import Path

import torch
from PIL import Image

PROD_REPO = Path("/mnt/d/cx/projects/01_DigitalSurveryCv2D/code/dl_momvc_v2")
sys.path.insert(0, str(PROD_REPO / "third_party" / "deimv2_obb"))
from engine.deim.obb_geometry import affine_obb  # noqa: E402
from engine.data.transforms.obb_transforms import OBBResize  # noqa: E402
from engine.deim.postprocessor import PostProcessor  # noqa: E402

OUT = OUT_ROOT / "stage1_roundtrip"
OUT.mkdir(parents=True, exist_ok=True)


def main():
    torch.manual_seed(0)
    result = {}

    # --- 1) OBBResize check -------------------------------------------------
    w_src, h_src = 1428, 3000  # median business aspect ~0.476
    boxes = torch.tensor([
        [714.0, 1500.0, 160.0, 80.0, 0.7853981633974483],   # 45 deg
        [500.0, 1000.0, 64.0, 32.0, 0.0],                    # axis aligned
        [900.0, 2200.0, 160.0, 32.0, 1.4],                   # rotated elongated
    ], dtype=torch.float32)
    img = Image.new("RGB", (w_src, h_src), (128, 128, 128))
    tgt = {"boxes": boxes.clone(), "labels": torch.zeros(len(boxes), dtype=torch.long)}
    resize = OBBResize([1280, 1280])
    out_img, out_tgt, _ = resize((img, tgt, None))
    got = out_tgt["boxes"]
    want = affine_obb(boxes, sx=1280 / w_src, sy=1280 / h_src)
    resize_max_abs_diff = float((got - want).abs().max())
    result["obb_resize"] = {
        "sx": 1280 / w_src, "sy": 1280 / h_src,
        "max_abs_diff_boxes": resize_max_abs_diff,
        "orig_size_written": [int(v) for v in out_tgt["orig_size"].tolist()],
        "matches_affine_obb": resize_max_abs_diff < 1e-5,
    }

    # --- 2) PostProcessor check --------------------------------------------
    N = 4
    post = PostProcessor(num_classes=11, use_focal_loss=True, num_top_queries=N, box_mode="obb")
    post = post.deploy()  # same deploy_mode as production adapter
    # normalized boxes (cx,cy,w,h,theta) in [0,1]; small non-zero logits so topk picks them.
    norm = torch.tensor([
        [0.50, 0.50, 0.10, 0.05, 0.7853981633974483],
        [0.30, 0.40, 0.05, 0.02, 0.0],
        [0.70, 0.80, 0.20, 0.03, 1.2],
        [0.10, 0.90, 0.02, 0.01, 2.9],
    ], dtype=torch.float32)
    logits = torch.full((1, N, 11), -10.0)
    for i in range(N):
        logits[0, i, i % 11] = 5.0
    outputs = {"pred_logits": logits, "pred_boxes": norm.unsqueeze(0)}
    orig_w, orig_h = w_src, h_src
    labels, boxes_out, scores = post(outputs, torch.tensor([[orig_w, orig_h]], dtype=torch.float32))
    boxes_out = boxes_out[0]
    # manual "current" mapping: normalized * orig size on cx,cy,w,h; theta unchanged
    want2 = norm.clone()
    want2[:, 0] *= orig_w
    want2[:, 1] *= orig_h
    want2[:, 2] *= orig_w
    want2[:, 3] *= orig_h
    # match returned boxes to normalized inputs via cx/cy (post topk reorders them)
    max_diff = 0.0
    for b in boxes_out:
        d = torch.abs(want2 - b[None, :]).max(dim=1).values
        max_diff = max(max_diff, float(d.min()))
    result["postprocessor"] = {
        "orig_size": [orig_w, orig_h],
        "max_abs_diff_vs_scaled_normalized": max_diff,
        "matches_current_mapping": max_diff < 1e-4,
        "theta_preserved": bool(torch.allclose(boxes_out[:, 4].sort().values, norm[:, 4].sort().values, atol=1e-6)),
    }

    (OUT / "code_replication_check.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    ok = result["obb_resize"]["matches_affine_obb"] and result["postprocessor"]["matches_current_mapping"]
    print("REPLICATION_OK" if ok else "REPLICATION_MISMATCH")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
