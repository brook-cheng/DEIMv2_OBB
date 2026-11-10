"""Encoder top-k candidate coverage probe.

Checks whether, before the decoder, the selected top-k anchors already cover
each GT (best IoU of the 300 selected encoder reference boxes), and which
encoder level the selected tokens come from.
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
from engine.deim.deim_decoder import shifted_norm_to_physical_rad  # noqa: E402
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
    files = sorted(p for p in Path(args.img_dir).iterdir() if p.suffix.lower() in IMG_EXTS)
    if args.limit:
        files = files[: args.limit]
    rows = []
    print(f"patches={len(files)}", flush=True)
    for start in range(0, len(files), args.batch_size):
        chunk = files[start:start + args.batch_size]
        x = torch.stack([preprocess(p, size_hw) for p in chunk]).to(args.device)
        with torch.no_grad():
            feats = model.backbone(x)
            enc = model.encoder(feats)
            memory, spatial_shapes = dtrans._get_encoder_input(enc)
            anchors = dtrans.anchors
            valid_mask = dtrans.valid_mask
            if anchors.shape[0] == 1 and memory.shape[0] > 1:
                anchors = anchors.repeat(memory.shape[0], 1, 1)
            memory = valid_mask.to(memory.dtype) * memory
            logits = dtrans.enc_score_head(memory)  # [B,T,C]
            scores = logits.max(-1).values          # [B,T]
            topk = min(dtrans.num_queries, scores.shape[1])
            topk_scores, topk_ind = torch.topk(scores, topk, dim=-1)  # [B,K]
            topk_anchors = anchors.gather(1, topk_ind.unsqueeze(-1).expand(-1, -1, anchors.shape[-1]))
            topk_memory = memory.gather(1, topk_ind.unsqueeze(-1).expand(-1, -1, memory.shape[-1]))
            ref_unact = dtrans.enc_bbox_head(topk_memory) + topk_anchors
            ref = torch.sigmoid(ref_unact)
            if getattr(dtrans, "box_mode", "hbb") == "obb":
                ref = torch.cat([ref[..., :4], shifted_norm_to_physical_rad(ref[..., 4:])], dim=-1)
            ref = ref * torch.tensor([size_hw[1], size_hw[0], size_hw[1], size_hw[0], 1.0],
                                     device=ref.device, dtype=ref.dtype)
            ref_boxes = xywhr_to_xyxyxyxy(ref).cpu().numpy()  # [B,K,4,2]
            # token level of topk indices (per image)
            sizes = [h * w for h, w in spatial_shapes]
            cum = np.cumsum([0] + sizes)
            ind_np = topk_ind.cpu().numpy()
            lev_by_b = np.zeros((ind_np.shape[0], topk), dtype=np.int16)
            for li in range(len(sizes)):
                lev_by_b[(ind_np >= cum[li]) & (ind_np < cum[li + 1])] = li
            for bi, p in enumerate(chunk):
                gts = read_gt(Path(args.gt_dir) / (p.stem + ".txt"))
                if not gts:
                    continue
                rc = ref_boxes[bi]
                for gt in gts:
                    gc = gt["corners"]
                    gctr = gc.mean(0); gr = np.linalg.norm(gc - gctr, axis=1).max()
                    qctr = rc.mean(1); qr = np.linalg.norm(rc - qctr[:, None, :], axis=2).max(1)
                    d = np.linalg.norm(qctr - gctr, axis=1)
                    cand = np.where(d <= gr + qr)[0]
                    best = 0.0
                    for k in cand:
                        iou = poly_iou(rc[k], gc)
                        if iou > best:
                            best = iou
                    short, long, ang, aspect = geom(gc)
                    rows.append({"patch": p.stem, "cls": gt["cls"], "short": float(short),
                                 "long": float(long), "angle": float(ang), "aspect": float(aspect),
                                 "best_iou": float(best), "n_cand": int(len(cand)),
                                 "levels": {str(i): int((lev_by_b[bi] == i).sum()) for i in range(len(sizes))}})
        done = min(start + len(chunk), len(files))
        if done % (args.batch_size * 10) < args.batch_size or done == len(files):
            print(f"[{done}/{len(files)}] rows={len(rows)}", flush=True)

    # aggregate
    def bucket(s):
        return "<16" if s < 16 else "16-32" if s < 32 else "32-96" if s < 96 else ">=96"
    cls_list = sorted({r["cls"] for r in rows})
    summary = {"n": len(rows), "classes": {}, "by_size": {}}
    for c in cls_list:
        rs = [r for r in rows if r["cls"] == c]
        summary["classes"][c] = {
            "n": len(rs),
            "cov50": float(np.mean([r["best_iou"] >= 0.5 for r in rs])),
            "cov30": float(np.mean([r["best_iou"] >= 0.3 for r in rs])),
            "mean_iou": float(np.mean([r["best_iou"] for r in rs])),
            "levels_mean": np.mean([[r["levels"].get(str(i), 0) for i in range(3)] for r in rs], axis=0).round(3).tolist(),
        }
    for b in ["<16", "16-32", "32-96", ">=96"]:
        rs = [r for r in rows if bucket(r["short"]) == b]
        if rs:
            summary["by_size"][b] = {"n": len(rs), "cov50": float(np.mean([r["best_iou"] >= 0.5 for r in rs])),
                                     "mean_iou": float(np.mean([r["best_iou"] for r in rs]))}
    Path(args.out).write_text(json.dumps({"rows": rows, "summary": summary}, ensure_ascii=False, indent=2))
    print(f"wrote {args.out} rows={len(rows)}", flush=True)


if __name__ == "__main__":
    main()
