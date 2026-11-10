"""Stage probe: encoder ref -> decoder L0 pre_bboxes -> L0 inter_ref_bbox -> final.

For every GT, find the encoder reference query q with the best IoU; then track
the SAME query through:
  encoder reference box
  decoder layer-0 pre_bboxes (pre_bbox_head + pre_angle_head, before FDR)
  decoder layer-0 inter_ref_bbox (after dec_bbox_head + Integral + distance2bbox_obb)
  decoder final box
This localizes the coverage loss between stages.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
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
from engine.deim.utils import inverse_sigmoid  # noqa: E402
from engine.deim.obb_geometry import xywhr_to_xyxyxyxy  # noqa: E402

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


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
    return TF.normalize(TF.to_tensor(im), MEAN, STD)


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


def to_quads(boxes, size_hw):
    """normalized xywhr with shifted-norm theta -> pixel corners."""
    boxes = torch.cat([boxes[..., :4], shifted_norm_to_physical_rad(boxes[..., 4:])], -1)
    boxes = boxes * torch.tensor([size_hw[1], size_hw[0], size_hw[1], size_hw[0], 1.0],
                                 device=boxes.device, dtype=boxes.dtype)
    return xywhr_to_xyxyxyxy(boxes).cpu().numpy()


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
    inner = dtrans.decoder
    captured = {}

    def pre_hook(module, inp, out):
        captured["pre_out"] = out.detach()

    def angle_hook(module, inp, out):
        captured["angle_out"] = out.detach()

    h1 = dtrans.pre_bbox_head.register_forward_hook(pre_hook)
    h2 = dtrans.pre_angle_head.register_forward_hook(angle_hook)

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
            memory, shapes = dtrans._get_encoder_input(enc)
            init_contents, init_refs, _, _ = dtrans._get_decoder_input(memory, shapes)
            captured.clear()
            inner.training = True
            out_bboxes, out_logits, _, _, _, _ = inner(
                target=init_contents, ref_points_unact=init_refs, memory=memory,
                spatial_shapes=shapes, dec_bbox_head=dtrans.dec_bbox_head,
                score_head=dtrans.dec_score_head, query_pos_head=dtrans.query_pos_head,
                pre_bbox_head=dtrans.pre_bbox_head, integral=dtrans.integral,
                up=dtrans.up, reg_scale=dtrans.reg_scale, attn_mask=None, dn_meta=None,
                pre_angle_head=dtrans.pre_angle_head, query_angle_head=dtrans.query_angle_head,
                dec_angle_head=dtrans.dec_angle_head,
            )
            inner.training = False

            # encoder reference (normalized -> pixel quads)
            enc_ref = torch.sigmoid(init_refs)
            enc_quads = to_quads(enc_ref, size_hw)
            # decoder L0 pre_bboxes: 4D pre_bbox_head + angle branch
            ref4 = torch.sigmoid(init_refs[..., :4])
            pre4 = torch.sigmoid(captured["pre_out"] + inverse_sigmoid(ref4))
            ref_angle = torch.sigmoid(init_refs)
            angle = torch.sigmoid(captured["angle_out"] + inverse_sigmoid(ref_angle[..., 4:]))
            pre5 = torch.cat([pre4, angle], dim=-1)
            pre_quads = to_quads(pre5, size_hw)
            # L0 inter_ref_bbox and final
            l0_quads = to_quads(out_bboxes[0], size_hw)
            fin_quads = to_quads(out_bboxes[-1], size_hw)
            # score/logit info at L0 (optional)
            l0_scores = out_logits[0].sigmoid().max(-1).values.cpu().numpy()

        for bi, p in enumerate(chunk):
            gts = read_gt(Path(args.gt_dir) / (p.stem + ".txt"))
            for gt in gts:
                gc = gt["corners"]
                ious_enc = np.array([poly_iou(q, gc) for q in enc_quads[bi]])
                q = int(np.argmax(ious_enc))
                rows.append({
                    "patch": p.stem, "cls": gt["cls"],
                    "short": float(min(np.linalg.norm(gc[1] - gc[0]), np.linalg.norm(gc[3] - gc[0]))),
                    "q": q,
                    "enc_iou": float(ious_enc[q]),
                    "pre_iou": float(poly_iou(pre_quads[bi][q], gc)),
                    "l0_iou": float(poly_iou(l0_quads[bi][q], gc)),
                    "final_iou": float(poly_iou(fin_quads[bi][q], gc)),
                    "l0_score": float(l0_scores[bi][q]),
                })
        done = min(start + len(chunk), len(files))
        if done % (args.batch_size * 20) < args.batch_size or done == len(files):
            print(f"[{done}/{len(files)}] rows={len(rows)}", flush=True)

    h1.remove(); h2.remove()
    Path(args.out).write_text(json.dumps(rows, ensure_ascii=False))
    print("wrote", args.out, "rows=", len(rows), flush=True)


if __name__ == "__main__":
    main()
