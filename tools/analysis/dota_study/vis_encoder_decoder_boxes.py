"""Visual evidence: encoder top-k reference boxes -> decoder layer-0 boxes.

For selected patches/GTs:
  green  = GT OBB
  blue   = encoder top-k reference boxes (thick = boxes that cover the GT)
  red    = encoder reference box that covered the GT but whose same-query L0 box lost it
  yellow = decoder layer-0 box of that same query
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image

REPO = "/mnt/d/cx/thired/deimv2_daod"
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
TARGETS = ["small-vehicle", "ship", "bridge", "large-vehicle",
           "basketball-court", "helicopter"]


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
    return min(e1, e2), max(e1, e2)


def _scale(corners, factor):
    c = corners.mean(0)
    return (corners - c) * factor + c


def draw(img, gt, refs, ref_ious, l0, l0_iou, best_ref, qidx, record, out_path):
    vis = img.copy()
    gc = gt
    gctr = gc.mean(0)
    gdiag = np.linalg.norm(gc - gctr, axis=1).max()
    # nearby encoder refs: light blue, at most 25 closest
    cand = sorted((k for k in range(len(refs)) if np.linalg.norm(refs[k].mean(0) - gctr) <= 2.2 * gdiag),
                  key=lambda k: np.linalg.norm(refs[k].mean(0) - gctr))[:25]
    for k in cand:
        if k == best_ref:
            continue
        overlay = vis.copy()
        cv2.polylines(overlay, [refs[k].astype(np.int32)], True, (255, 160, 90), 1)
        vis = cv2.addWeighted(overlay, 0.30, vis, 0.70, 0)
    # best covering encoder ref: blue; if L0 lost: red outline offset slightly so both visible
    cv2.polylines(vis, [refs[best_ref].astype(np.int32)], True, (255, 80, 0), 3)
    if l0_iou < 0.5:
        red = _scale(refs[best_ref], 1.04).astype(np.int32)
        cv2.polylines(vis, [red], True, (0, 0, 255), 2)
    # same-query L0 box: yellow (offset slightly), plus arrow ref-center -> L0-center
    yellow = _scale(l0[qidx], 1.02).astype(np.int32)
    cv2.polylines(vis, [yellow], True, (0, 255, 255), 3)
    cv2.arrowedLine(vis, tuple(refs[best_ref].mean(0).astype(int)),
                    tuple(l0[qidx].mean(0).astype(int)), (0, 165, 255), 2, tipLength=0.12)
    # GT green
    cv2.polylines(vis, [gc.astype(np.int32)], True, (0, 220, 0), 3)
    # zoom: union of GT + covering ref + L0 box
    pts = np.concatenate([gc, refs[best_ref], l0[qidx]], axis=0)
    xmin, ymin = pts.min(0); xmax, ymax = pts.max(0)
    margin = max(xmax - xmin, ymax - ymin) * 0.30 + 8
    x0 = max(0, int(xmin - margin)); x1 = min(vis.shape[1], int(xmax + margin))
    y0 = max(0, int(ymin - margin)); y1 = min(vis.shape[0], int(ymax + margin))
    crop = vis[y0:y1, x0:x1]
    if crop.size:
        crop = cv2.resize(crop, (512, 512), interpolation=cv2.INTER_LINEAR)
        vis = np.hstack([cv2.resize(vis, (512, 512)), crop])
    # legend / text
    cv2.rectangle(vis, (0, 0), (vis.shape[1], 58), (0, 0, 0), -1)
    cv2.putText(vis, f"{record['cls']}  refIoU={record['ref_iou']:.2f}  L0IoU={record['l0_iou']:.2f}  "
                     f"size={record['short']:.1f}px", (8, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(vis, "GT=green  encoder-ref=blue  lost-ref=red  L0-box=yellow", (8, 48),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), vis)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--img-dir", required=True)
    ap.add_argument("--gt-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max-lost-per-class", type=int, default=2)
    ap.add_argument("--max-success", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg, model = load_model(args.config, args.checkpoint, args.device)
    size_hw = cfg.yaml_cfg["eval_spatial_size"]
    dtrans = model.decoder
    inner = dtrans.decoder
    files = sorted(p for p in Path(args.img_dir).iterdir() if p.suffix.lower() in IMG_EXTS)
    if args.limit:
        files = files[: args.limit]
    lost_counts = Counter()
    success_count = 0
    records = []
    for fi, p in enumerate(files):
        x = preprocess(p, size_hw).unsqueeze(0).to(args.device)
        img = cv2.imread(str(p))
        with torch.no_grad():
            feats = model.backbone(x)
            enc = model.encoder(feats)
            memory, spatial_shapes = dtrans._get_encoder_input(enc)
            anchors = dtrans.anchors
            valid_mask = dtrans.valid_mask
            if anchors.shape[0] == 1 and memory.shape[0] > 1:
                anchors = anchors.repeat(memory.shape[0], 1, 1)
            memory = valid_mask.to(memory.dtype) * memory
            logits = dtrans.enc_score_head(memory)
            scores = logits.max(-1).values
            topk = min(dtrans.num_queries, scores.shape[1])
            _, topk_ind = torch.topk(scores, topk, dim=-1)
            topk_anchors = anchors.gather(1, topk_ind.unsqueeze(-1).expand(-1, -1, anchors.shape[-1]))
            topk_memory = memory.gather(1, topk_ind.unsqueeze(-1).expand(-1, -1, memory.shape[-1]))
            ref_unact = dtrans.enc_bbox_head(topk_memory) + topk_anchors
            ref = torch.sigmoid(ref_unact)
            if getattr(dtrans, "box_mode", "hbb") == "obb":
                ref = torch.cat([ref[..., :4], shifted_norm_to_physical_rad(ref[..., 4:])], dim=-1)
            ref = ref * torch.tensor([size_hw[1], size_hw[0], size_hw[1], size_hw[0], 1.0],
                                     device=ref.device, dtype=ref.dtype)
            ref_quads = xywhr_to_xyxyxyxy(ref).cpu().numpy()[0]
            with torch.no_grad():
                init_contents, init_refs, _, _ = dtrans._get_decoder_input(memory, spatial_shapes)
                inner.training = True
                out_bboxes, _, _, _, _, _ = inner(
                    target=init_contents, ref_points_unact=init_refs, memory=memory,
                    spatial_shapes=spatial_shapes, dec_bbox_head=dtrans.dec_bbox_head,
                    score_head=dtrans.dec_score_head, query_pos_head=dtrans.query_pos_head,
                    pre_bbox_head=dtrans.pre_bbox_head, integral=dtrans.integral,
                    up=dtrans.up, reg_scale=dtrans.reg_scale, attn_mask=None, dn_meta=None,
                    pre_angle_head=dtrans.pre_angle_head, query_angle_head=dtrans.query_angle_head,
                    dec_angle_head=dtrans.dec_angle_head,
                )
                inner.training = False
            l0_boxes = out_bboxes[0][0]  # [Q,5]
            l0_boxes = torch.cat([l0_boxes[:, :4], shifted_norm_to_physical_rad(l0_boxes[:, 4:5])], -1)
            l0_boxes = l0_boxes * torch.tensor([size_hw[1], size_hw[0], size_hw[1], size_hw[0], 1.0],
                                               device=l0_boxes.device)
            l0_quads = xywhr_to_xyxyxyxy(l0_boxes).cpu().numpy()
        gts = read_gt(Path(args.gt_dir) / (p.stem + ".txt"))
        for gi, gt in enumerate(gts):
            if gt["cls"] not in TARGETS:
                continue
            gc = gt["corners"]
            ious = np.array([poly_iou(q, gc) for q in ref_quads])
            covering = np.where(ious >= 0.5)[0]
            if len(covering) == 0:
                continue
            j = int(covering[np.argmax(ious[covering])])
            l0_iou = poly_iou(l0_quads[j], gc)
            short, long = geom(gc)
            gt_area = abs(cv2.contourArea(gc)) + 1e-9
            l0_area = abs(cv2.contourArea(l0_quads[j])) + 1e-9
            l0_ratio = l0_area / gt_area
            rec = {"patch": p.stem, "cls": gt["cls"], "gt_idx": gi, "short": float(short),
                   "ref_iou": float(ious[j]), "l0_iou": float(l0_iou), "query": int(j),
                   "l0_area_ratio": float(l0_ratio)}
            if 0.05 <= l0_iou < 0.5 and l0_ratio <= 5.0 and lost_counts[gt["cls"]] < args.max_lost_per_class:
                path = out / f"lost_{gt['cls']}_{p.stem}_{gi}.png"
                draw(img, gc, ref_quads, ious, l0_quads, l0_iou, j, j, rec, path)
                lost_counts[gt["cls"]] += 1
                rec["type"] = "lost"; rec["path"] = str(path); records.append(rec)
            elif l0_iou >= 0.5 and success_count < args.max_success and gt["cls"] == "small-vehicle":
                path = out / f"success_{gt['cls']}_{p.stem}_{gi}.png"
                draw(img, gc, ref_quads, ious, l0_quads, l0_iou, j, j, rec, path)
                success_count += 1
                rec["type"] = "success"; rec["path"] = str(path); records.append(rec)
        if fi % 100 == 0:
            print(f"[{fi}/{len(files)}] lost={sum(lost_counts.values())} success={success_count}", flush=True)
        if sum(lost_counts.values()) >= args.max_lost_per_class * len(TARGETS) and success_count >= args.max_success:
            break
    (out / "records.json").write_text(json.dumps(records, ensure_ascii=False, indent=2))
    print("done", lost_counts, "success", success_count, "->", out)


if __name__ == "__main__":
    main()
