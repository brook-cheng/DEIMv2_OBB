#!/usr/bin/env python3
"""Render source-space comparison examples: GT vs D2a(current) vs D2b(candidate)."""
from __future__ import annotations
from pathlib import Path as _Path
_PROJ = _Path(__file__).resolve().parents[4]
OUT_ROOT = _PROJ / 'out' / 'deim_optimization' / 'stage2'

import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
DATA = Path("/mnt/d/project_data/model_test/deimv2_obb_train_data/jyz")
GEOM = Path("/mnt/d/cx/projects/01_DigitalSurveryCv2D/code/dl_momvc_v2/third_party/deimv2_obb")
sys.path.insert(0, str(GEOM))
sys.path.insert(0, str(HERE))
from engine.deim.obb_geometry import xywhr_to_xyxyxyxy, xyxyxyxy_to_xywhr  # noqa: E402
from eval_three_views import parse_label_file, box_to_poly, poly_to_box  # noqa: E402

OUT = OUT_ROOT / "examples"


def pick_images(preds: dict, n: int = 4):
    scores = []
    for name, rec in preds.items():
        lp = DATA / "labels/val" / (Path(name).stem + ".txt")
        if not lp.exists():
            continue
        gts = parse_label_file(lp, rec["src_w"], rec["src_h"])
        aspect = rec["src_w"] / rec["src_h"]
        scores.append((len(gts), abs(math.log(aspect)), name, len(gts), aspect))
    scores.sort(key=lambda x: (-x[0], -x[1]))
    picks = [r[2] for r in scores[:n]]
    # add an elongated-aspect image if not already present
    el = [r for r in scores if r[3] > 3]
    if el and el[0][2] not in picks:
        picks[-1] = el[0][2]
    return picks


def draw(img: Image.Image, rec: dict, gts, name: str) -> Image.Image:
    w, h = img.size
    scale = 900.0 / max(w, h)
    small = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.LANCZOS)
    d = ImageDraw.Draw(small)
    for cls, poly in gts:
        pts = [(p[0] * scale, p[1] * scale) for p in poly]
        d.polygon(pts, outline=(0, 0, 0), width=3)
    for lab, box, sc in zip(rec["labels"], rec["boxes"], rec["scores"]):
        if sc < 0.3:
            continue
        # D2a
        cx, cy, bw, bh, th = box
        a = [cx * w / 1280.0, cy * h / 1280.0, bw * w / 1280.0, bh * h / 1280.0, th]
        pa = box_to_poly(a)
        d.polygon([(p[0] * scale, p[1] * scale) for p in pa], outline=(220, 30, 30), width=2)
        # D2b
        net = box_to_poly(box)
        src = net.copy()
        src[:, 0] /= 1280.0 / w
        src[:, 1] /= 1280.0 / h
        pb = box_to_poly(poly_to_box(src))
        d.polygon([(p[0] * scale, p[1] * scale) for p in pb], outline=(30, 80, 220), width=2)
    bar = 42
    canvas = Image.new("RGB", (small.size[0], small.size[1] + bar), (245, 245, 245))
    canvas.paste(small, (0, bar))
    dd = ImageDraw.Draw(canvas)
    dd.text((8, 8), f"{name[:60]}  {w}x{h}  GT={len(gts)}  (black=GT, red=current, blue=candidate, score>=0.3)",
            fill=(20, 20, 20))
    return canvas


def main():
    preds_path = OUT_ROOT / "preds" / "preds_val.jsonl"
    preds = {}
    with preds_path.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            preds[r["image"]] = r
    picks = pick_images(preds, 4)
    OUT.mkdir(parents=True, exist_ok=True)
    panels = []
    for name in picks:
        rec = preds[name]
        img = Image.open(DATA / "images/val" / name).convert("RGB")
        gts = parse_label_file(DATA / "labels/val" / (Path(name).stem + ".txt"), rec["src_w"], rec["src_h"])
        panels.append(draw(img, rec, gts, name))
    w = max(p.size[0] for p in panels)
    rowh = [p.size[1] for p in panels]
    canvas = Image.new("RGB", (w * 2, rowh[0] + rowh[1] + 10), (255, 255, 255))
    canvas.paste(panels[0], (0, 0)); canvas.paste(panels[1], (w, 0))
    canvas.paste(panels[2], (0, rowh[0] + 10)); canvas.paste(panels[3], (w, rowh[0] + 10))
    out = OUT / "source_space_examples.jpg"
    canvas.save(out, quality=88)
    print("saved", out, "images:", picks)


if __name__ == "__main__":
    main()
