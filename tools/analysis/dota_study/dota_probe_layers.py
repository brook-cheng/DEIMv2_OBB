"""Layer B probe: collect per-decoder-layer predictions and query coverage on DOTA val.

Uses the non-deployed model so the inner TransformerDecoder can be called in
"collect all layers" mode.  No gradients, no weights changed.

Outputs (out_dir):
  layer_preds/batch_XXXX.npz   per-layer top-k predictions for later AP analysis
  coverage.npz                 per-GT best query IoU/score/label per layer + duplicate count
  summary.json                 coverage/duplicate aggregates by class/size/angle
"""
from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image

import sys

REPO = Path(__import__("os").environ.get("DEIM_REPO", "/home/cx/cx_dir/projects/deimv2_daod"))
sys.path.insert(0, str(REPO))

from engine.core import YAMLConfig  # noqa: E402
from engine.deim.deim_decoder import shifted_norm_to_physical_rad  # noqa: E402
from engine.deim.obb_geometry import xywhr_to_xyxyxyxy  # noqa: E402

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def load_model(config, ckpt_path, device):
    cfg = YAMLConfig(config, resume=None)
    if "HGNetv2" in cfg.yaml_cfg:
        cfg.yaml_cfg["HGNetv2"]["pretrained"] = False
    ckpt = torch.load(ckpt_path, map_location="cpu")
    state = ckpt["ema"]["module"] if "ema" in ckpt else ckpt["model"]
    cfg.model.load_state_dict(state)
    model = cfg.model.to(device).eval()
    return cfg, model


def load_gt(gt_path: Path):
    gts = []
    if not gt_path.exists():
        return gts
    for ln in gt_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = ln.split()
        if len(parts) < 9:
            continue
        try:
            coords = [float(v) for v in parts[:8]]
        except ValueError:
            continue
        corners = np.array(coords, dtype=np.float32).reshape(4, 2)
        name = parts[8]
        diff = int(parts[9]) if len(parts) > 9 and parts[9].isdigit() else 0
        gts.append({"corners": corners, "cls": name, "difficult": diff})
    return gts


def preprocess(path: Path, size_hw):
    im = Image.open(path).convert("RGB")
    w, h = im.size
    im = TF.resize(im, list(size_hw))
    x = TF.to_tensor(im)
    x = TF.normalize(x, IMAGENET_MEAN, IMAGENET_STD)
    return x, (w, h)


def box_geom(corners):
    e1 = np.linalg.norm(corners[1] - corners[0])
    e2 = np.linalg.norm(corners[3] - corners[0])
    short, long = min(e1, e2), max(e1, e2)
    v = corners[1] - corners[0] if e1 >= e2 else corners[3] - corners[0]
    angle = math.degrees(math.atan2(v[1], v[0])) % 180.0
    return short, long, angle, long / max(short, 1e-9)


def center_radius(corners):
    c = corners.mean(axis=0)
    r = np.linalg.norm(corners - c, axis=1).max()
    return c, r


def candidate_pairs(gt_corners, query_corners):
    """Return indices of query candidates whose centre is near the GT."""
    gc, gr = center_radius(gt_corners)
    qc = query_corners.mean(axis=1)
    qr = np.linalg.norm(query_corners - qc[:, None, :], axis=2).max(axis=1)
    d = np.linalg.norm(qc - gc, axis=1)
    return np.where(d <= (gr + qr))[0]


def poly_iou(a, b):
    area_a = abs(cv2.contourArea(a))
    area_b = abs(cv2.contourArea(b))
    if area_a <= 0 or area_b <= 0:
        return 0.0
    inter, _ = cv2.intersectConvexConvex(a, b)
    return max(float(inter), 0.0) / (area_a + area_b + 1e-9 - inter)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--img-dir", required=True)
    ap.add_argument("--gt-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="debug: only first N patches")
    ap.add_argument("--save-preds", action="store_true", default=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    (out_dir / "layer_preds").mkdir(parents=True, exist_ok=True)
    cfg, model = load_model(args.config, args.checkpoint, args.device)
    size_hw = cfg.yaml_cfg["eval_spatial_size"]
    dtrans = model.decoder
    inner = dtrans.decoder
    num_top_queries = int(getattr(dtrans, "num_queries", 300))
    print(f"eval_size={size_hw} topk={num_top_queries} device={args.device}", flush=True)

    files = sorted(p for p in Path(args.img_dir).iterdir() if p.suffix.lower() in IMG_EXTS)
    if args.limit:
        files = files[: args.limit]
    print(f"patches={len(files)}", flush=True)

    cover_rows = []  # dict per GT: patch, cls, geom, per-layer best iou/score/label, dup50
    t0 = time.time()
    for start in range(0, len(files), args.batch_size):
        chunk = files[start : start + args.batch_size]
        tensors, metas = [], []
        for p in chunk:
            x, _ = preprocess(p, size_hw)
            tensors.append(x)
        images = torch.stack(tensors).to(args.device)

        with torch.no_grad():
            feats = model.backbone(images)
            enc_feats = model.encoder(feats)
            memory, spatial_shapes = dtrans._get_encoder_input(enc_feats)
            init_contents, init_refs, _, _ = dtrans._get_decoder_input(memory, spatial_shapes)
            inner.training = True
            out_bboxes, out_logits, out_corners, out_refs, _, _ = inner(
                target=init_contents,
                ref_points_unact=init_refs,
                memory=memory,
                spatial_shapes=spatial_shapes,
                dec_bbox_head=dtrans.dec_bbox_head,
                score_head=dtrans.dec_score_head,
                query_pos_head=dtrans.query_pos_head,
                pre_bbox_head=dtrans.pre_bbox_head,
                integral=dtrans.integral,
                up=dtrans.up,
                reg_scale=dtrans.reg_scale,
                attn_mask=None,
                dn_meta=None,
                pre_angle_head=dtrans.pre_angle_head,
                query_angle_head=dtrans.query_angle_head,
                dec_angle_head=dtrans.dec_angle_head,
            )
            inner.training = False

        fused = torch.cat([out_bboxes[..., :4], shifted_norm_to_physical_rad(out_bboxes[..., 4:])], dim=-1)
        fused = fused * torch.tensor([size_hw[1], size_hw[0], size_hw[1], size_hw[0], 1.0],
                                     device=fused.device, dtype=fused.dtype)
        scores = out_logits.sigmoid()
        L, B, Q, C = scores.shape
        scores_flat = scores.reshape(L * B, Q * C)
        top_scores, top_idx = torch.topk(scores_flat, num_top_queries, dim=-1)
        top_labels = (top_idx % C)
        q_idx = top_idx // C
        boxes_flat = fused.reshape(L * B, Q, 5)
        top_boxes = boxes_flat.gather(1, q_idx.unsqueeze(-1).expand(-1, -1, 5))
        top_boxes = top_boxes.reshape(L, B, num_top_queries, 5).cpu().numpy()
        top_scores = top_scores.reshape(L, B, num_top_queries).cpu().numpy()
        top_labels = top_labels.reshape(L, B, num_top_queries).cpu().numpy().astype(np.int16)

        if args.save_preds:
            np.savez_compressed(
                out_dir / "layer_preds" / f"batch_{start:05d}.npz",
                patch=np.array([p.stem for p in chunk]),
                boxes=top_boxes.astype(np.float32),
                scores=top_scores.astype(np.float32),
                labels=top_labels,
            )

        # coverage / duplicates against GT (CPU)
        for bi, p in enumerate(chunk):
            gt_list = load_gt(Path(args.gt_dir) / (p.stem + ".txt"))
            if not gt_list:
                continue
            for gt in gt_list:
                geom = box_geom(gt["corners"])
                row = {"patch": p.stem, "cls": gt["cls"], "difficult": gt["difficult"],
                       "short": geom[0], "long": geom[1], "angle": geom[2], "aspect": geom[3],
                       "layer_iou": [], "layer_score": [], "layer_label": [], "dup50": 0}
                for l in range(L):
                    qb = top_boxes[l, bi]  # already pixel xywhr top-k
                    qc = xywhr_to_xyxyxyxy(torch.tensor(qb, dtype=torch.float32)).numpy()
                    cand = candidate_pairs(gt["corners"], qc)
                    best_iou, best_s, best_lab = 0.0, 0.0, -1
                    for j in cand:
                        iou = poly_iou(qc[j], gt["corners"])
                        if iou > best_iou:
                            best_iou, best_s, best_lab = iou, float(top_scores[l, bi, j]), int(top_labels[l, bi, j])
                    row["layer_iou"].append(best_iou)
                    row["layer_score"].append(best_s)
                    row["layer_label"].append(best_lab)
                    if l == L - 1 and best_iou >= 0.5:
                        # duplicates: count all queries overlapping this GT at >=0.5
                        row["dup50"] = sum(1 for j in cand if poly_iou(qc[j], gt["corners"]) >= 0.5)
                cover_rows.append(row)

        done = min(start + len(chunk), len(files))
        if done % (args.batch_size * 20) < args.batch_size or done == len(files):
            print(f"[{done}/{len(files)}] {done/max(time.time()-t0,1e-6):.1f} img/s", flush=True)

    np.savez_compressed(
        out_dir / "coverage.npz",
        patch=np.array([r["patch"] for r in cover_rows]),
        cls=np.array([r["cls"] for r in cover_rows]),
        difficult=np.array([r["difficult"] for r in cover_rows], dtype=np.int16),
        short=np.array([r["short"] for r in cover_rows], dtype=np.float32),
        long=np.array([r["long"] for r in cover_rows], dtype=np.float32),
        angle=np.array([r["angle"] for r in cover_rows], dtype=np.float32),
        aspect=np.array([r["aspect"] for r in cover_rows], dtype=np.float32),
        layer_iou=np.array([r["layer_iou"] for r in cover_rows], dtype=np.float32),
        layer_score=np.array([r["layer_score"] for r in cover_rows], dtype=np.float32),
        layer_label=np.array([r["layer_label"] for r in cover_rows], dtype=np.int16),
        dup50=np.array([r["dup50"] for r in cover_rows], dtype=np.int16),
    )
    summary = {"n_gt": len(cover_rows), "layers": len(cover_rows[0]["layer_iou"]) if cover_rows else 0}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"done in {time.time()-t0:.0f}s, gts={len(cover_rows)}; wrote {out_dir}", flush=True)


if __name__ == "__main__":
    main()
