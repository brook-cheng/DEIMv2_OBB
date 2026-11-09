"""Cross-attention level-distribution probe for DOTA val.

Captures the softmax weights of each decoder layer's MSDeformableAttention and
aggregates, for each GT's best-matching query, the attention mass assigned to
encoder levels P3/P4/P5.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image

REPO = os.environ.get("DEIM_REPO", "/home/cx/cx_dir/projects/deimv2_daod")
sys.path.insert(0, REPO)

from engine.core import YAMLConfig  # noqa: E402
from engine.deim.obb_geometry import xywhr_to_xyxyxyxy  # noqa: E402

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
CLASSES = [
    "plane", "baseball-diamond", "bridge", "ground-track-field",
    "small-vehicle", "large-vehicle", "ship", "tennis-court",
    "basketball-court", "storage-tank", "soccer-ball-field", "roundabout",
    "harbor", "swimming-pool", "helicopter", "container-crane",
]


def load_model(config, ckpt, device):
    cfg = YAMLConfig(config, resume=None)
    if "HGNetv2" in cfg.yaml_cfg:
        cfg.yaml_cfg["HGNetv2"]["pretrained"] = False
    ckpt_obj = torch.load(ckpt, map_location="cpu")
    state = ckpt_obj["ema"]["module"] if "ema" in ckpt_obj else ckpt_obj["model"]
    cfg.model.load_state_dict(state)
    return cfg, cfg.model.to(device).eval()


def preprocess(path, size_hw):
    im = Image.open(path).convert("RGB")
    im = TF.resize(im, list(size_hw))
    return TF.normalize(TF.to_tensor(im), IMAGENET_MEAN, IMAGENET_STD)


def read_gt(path):
    out = []
    for ln in Path(path).read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = ln.split()
        if len(parts) < 9:
            continue
        try:
            coords = [float(v) for v in parts[:8]]
        except ValueError:
            continue
        diff = int(parts[9]) if len(parts) > 9 and parts[9].isdigit() else 0
        if diff:
            continue
        out.append({"corners": np.array(coords, np.float32).reshape(4, 2), "cls": parts[8]})
    return out


def poly_iou(a, b):
    aa = abs(cv2.contourArea(a)); ab = abs(cv2.contourArea(b))
    if aa <= 0 or ab <= 0:
        return 0.0
    inter, _ = cv2.intersectConvexConvex(a, b)
    return max(float(inter), 0.0) / (aa + ab - max(float(inter), 0.0) + 1e-9)


def geom(c):
    e1 = np.linalg.norm(c[1] - c[0]); e2 = np.linalg.norm(c[3] - c[0])
    short, long = min(e1, e2), max(e1, e2)
    v = c[1] - c[0] if e1 >= e2 else c[3] - c[0]
    ang = math.degrees(math.atan2(v[1], v[0])) % 180.0
    return short, long, ang, long / max(short, 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--img-dir", required=True)
    ap.add_argument("--gt-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    cfg, model = load_model(args.config, args.checkpoint, args.device)
    size_hw = cfg.yaml_cfg["eval_spatial_size"]
    dtrans = model.decoder
    layers = dtrans.decoder.layers
    captured = {}
    handles = []
    for li, layer in enumerate(layers):
        mod = layer.cross_attn.attention_weights
        def make_hook(idx):
            def hook(module, inp, out):
                captured[idx] = out.detach()
            return hook
        handles.append(mod.register_forward_hook(make_hook(li)))

    files = sorted(p for p in Path(args.img_dir).iterdir() if p.suffix.lower() in IMG_EXTS)
    if args.limit:
        files = files[: args.limit]
    rows = []
    print(f"patches={len(files)} decoder_layers={len(layers)}", flush=True)
    for start in range(0, len(files), args.batch_size):
        chunk = files[start:start + args.batch_size]
        x = torch.stack([preprocess(p, size_hw) for p in chunk]).to(args.device)
        with torch.no_grad():
            out = model(x)
        logits = out["pred_logits"]  # [B,Q,C]
        boxes = out["pred_boxes"]    # [B,Q,5]
        boxes = boxes * torch.tensor([size_hw[1], size_hw[0], size_hw[1], size_hw[0], 1.0],
                                     device=boxes.device, dtype=boxes.dtype)
        corners = xywhr_to_xyxyxyxy(boxes).cpu().numpy()  # [B,Q,4,2]
        scores = logits.sigmoid().cpu().numpy()
        for bi, p in enumerate(chunk):
            gts = read_gt(Path(args.gt_dir) / (p.stem + ".txt"))
            if not gts:
                continue
            qc = corners[bi]
            for gt in gts:
                gc = gt["corners"]
                # candidate center filter
                gctr = gc.mean(0); gr = np.linalg.norm(gc - gctr, axis=1).max()
                qctr = qc.mean(1); qr = np.linalg.norm(qc - qctr[:, None, :], axis=2).max(1)
                cand = np.where(np.linalg.norm(qctr - gctr, axis=1) <= gr + qr)[0]
                best_iou, bq = 0.0, -1
                for q in cand:
                    iou = poly_iou(qc[q], gc)
                    if iou > best_iou:
                        best_iou, bq = iou, int(q)
                if best_iou < 0.1 or bq < 0:
                    continue
                short, long, ang, aspect = geom(gc)
                rec = {"patch": p.stem, "cls": gt["cls"], "iou": float(best_iou), "query": int(bq),
                       "short": float(short), "long": float(long), "angle": float(ang),
                       "aspect": float(aspect), "layer_levels": [], "layer_entropy": []}
                for li in range(len(layers)):
                    raw = captured[li][bi, bq]  # [total_points] raw logits
                    total_points = raw.shape[0]
                    mod = layers[li].cross_attn
                    H = mod.num_heads
                    parts = mod.num_points_list
                    sumP = sum(parts)
                    if total_points != H * sumP:
                        continue
                    wt = torch.softmax(raw, dim=-1).reshape(H, sumP).sum(0)  # sum over heads
                    # level segments
                    lv = []
                    off = 0
                    for n in parts:
                        lv.append(float(wt[off:off + n].sum()))
                        off += n
                    s = sum(lv) + 1e-9
                    lv = [x / s for x in lv]
                    rec["layer_levels"].append(lv)
                    rec["layer_entropy"].append(float(-sum(x * math.log(x + 1e-9) for x in lv)))
                rows.append(rec)
        done = min(start + len(chunk), len(files))
        if done % (args.batch_size * 10) < args.batch_size or done == len(files):
            print(f"[{done}/{len(files)}] gts={len(rows)}", flush=True)

    for h in handles:
        h.remove()

    # aggregate
    agg = defaultdict(list)
    for r in rows:
        agg[r["cls"]].append(r)
    summary = {"n_gt": len(rows), "layers": len(layers), "classes": {}}
    for c, rs in agg.items():
        summary["classes"][c] = {}
        sizes = np.array([r["short"] for r in rs])
        for li in range(len(layers)):
            lv = np.array([r["layer_levels"][li] for r in rs])
            ent = np.array([r["layer_entropy"][li] for r in rs])
            summary["classes"][c][str(li)] = {
                "n": len(lv),
                "mean_level_weights": lv.mean(0).round(4).tolist(),
                "max_level_frac": float((lv.argmax(1) == lv.mean(0).argmax()).mean()),
                "mean_entropy": float(ent.mean()),
                "small_level_weights": lv[sizes < 16].mean(0).round(4).tolist() if (sizes < 16).any() else None,
            }
    Path(args.out).write_text(json.dumps({"rows": rows, "summary": summary}, ensure_ascii=False, indent=2))
    print(f"wrote {args.out} rows={len(rows)}", flush=True)


if __name__ == "__main__":
    main()
