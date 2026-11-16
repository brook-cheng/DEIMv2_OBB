"""P8/P9 probes: pre_bboxes -> L0 decomposition, head counterfactuals, distance and score analysis."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image

REPO = os.environ.get("DEIM_REPO", "/mnt/d/cx/thired/deimv2_daod")
sys.path.insert(0, REPO)
from engine.core import YAMLConfig  # noqa: E402
from engine.deim.deim_decoder import shifted_norm_to_physical_rad  # noqa: E402
from engine.deim.obb_geometry import xywhr_to_xyxyxyxy  # noqa: E402

MEAN = (0.485, 0.456, 0.406); STD = (0.229, 0.224, 0.225)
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
        c = np.array(coords, np.float32).reshape(4, 2)
        e1 = np.linalg.norm(c[1] - c[0]); e2 = np.linalg.norm(c[3] - c[0])
        w, h = (e1, e2) if e1 >= e2 else (e2, e1)
        v = c[1] - c[0] if e1 >= e2 else c[3] - c[0]
        theta = np.arctan2(v[1], v[0]) % np.pi
        out.append({"corners": c, "cls": parts[8], "short": float(min(w, h)),
                    "xywhr": np.array([c[:, 0].mean(), c[:, 1].mean(), w, h, theta], np.float32)})
    return out


def poly_iou(a, b):
    aa = abs(cv2.contourArea(a)); ab = abs(cv2.contourArea(b))
    if aa <= 0 or ab <= 0:
        return 0.0
    inter, _ = cv2.intersectConvexConvex(a, b)
    return max(float(inter), 0.0) / (aa + ab - max(float(inter), 0.0) + 1e-9)


def norm_phys(boxes, size_hw):
    b = torch.cat([boxes[..., :4], shifted_norm_to_physical_rad(boxes[..., 4:])], -1)
    return b * torch.tensor([size_hw[1], size_hw[0], size_hw[1], size_hw[0], 1.0],
                            device=boxes.device, dtype=boxes.dtype)


def quads(boxes_phys):
    return xywhr_to_xyxyxyxy(boxes_phys).cpu().numpy()


def center_radius(corners):
    c = corners.mean(axis=0)
    r = np.linalg.norm(corners - c[None, :], axis=1).max()
    return c, r


def candidate_indices(gt_corners, box_centers, box_radii, nc):
    """Upper-bound candidate filter: any intersecting convex box is kept."""
    gc, gr = center_radius(gt_corners)
    d = np.linalg.norm(box_centers - gc, axis=1)
    idx = np.where(d <= (gr + box_radii))[0]
    if idx.size == 0:
        return np.arange(nc)
    return idx


def mix(pre_box, l0_box, mode):
    """pre/l0 boxes are [5] physical (cx,cy,w,h,theta)."""
    if mode == "pre":
        b = pre_box
    elif mode == "l0":
        b = l0_box
    elif mode == "pre_xywh_l0_angle":
        b = np.concatenate([pre_box[:4], l0_box[4:5]])
    elif mode == "l0_xywh_pre_angle":
        b = np.concatenate([l0_box[:4], pre_box[4:5]])
    return b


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
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    args = ap.parse_args()
    if args.num_shards < 1 or not (0 <= args.shard_index < args.num_shards):
        raise SystemExit("invalid shard index/num-shards")
    cfg, model = load_model(args.config, args.checkpoint, args.device)
    size_hw = cfg.yaml_cfg["eval_spatial_size"]
    dtrans = model.decoder; inner = dtrans.decoder
    captured_dist = {}
    def dist_hook(module, inp, out):
        if "d0" not in captured_dist:
            captured_dist["d0"] = out.detach()
    h = dtrans.integral.register_forward_hook(dist_hook)
    files = sorted(p for p in Path(args.img_dir).iterdir() if p.suffix.lower() in IMG_EXTS)
    if args.limit:
        files = files[: args.limit]
    if args.num_shards > 1:
        files = [p for i, p in enumerate(files) if i % args.num_shards == args.shard_index]
    rows = []
    print(f"patches={len(files)} shard={args.shard_index}/{args.num_shards}", flush=True)
    for start in range(0, len(files), args.batch_size):
        chunk = files[start:start + args.batch_size]
        x = torch.stack([preprocess(p, size_hw) for p in chunk]).to(args.device)
        with torch.no_grad():
            feats = model.backbone(x); enc = model.encoder(feats)
            memory, shapes = dtrans._get_encoder_input(enc)
            init_contents, init_refs, _, _ = dtrans._get_decoder_input(memory, shapes)
            captured_dist.clear()
            inner.training = True
            out_bboxes, out_logits, _, _, pre_bboxes, pre_scores = inner(
                target=init_contents, ref_points_unact=init_refs, memory=memory, spatial_shapes=shapes,
                dec_bbox_head=dtrans.dec_bbox_head, score_head=dtrans.dec_score_head,
                query_pos_head=dtrans.query_pos_head, pre_bbox_head=dtrans.pre_bbox_head,
                integral=dtrans.integral, up=dtrans.up, reg_scale=dtrans.reg_scale,
                attn_mask=None, dn_meta=None, pre_angle_head=dtrans.pre_angle_head,
                query_angle_head=dtrans.query_angle_head, dec_angle_head=dtrans.dec_angle_head,
            )
            inner.training = False
            enc_phys = norm_phys(torch.sigmoid(init_refs), size_hw)
            pre_phys = norm_phys(pre_bboxes, size_hw)
            l0_phys = norm_phys(out_bboxes[0], size_hw)
            fin_phys = norm_phys(out_bboxes[-1], size_hw)
            enc_q = quads(enc_phys); pre_q = quads(pre_phys); l0_q = quads(l0_phys); fin_q = quads(fin_phys)
            pre_np = pre_phys.cpu().numpy(); l0_np = l0_phys.cpu().numpy()
            dist0 = captured_dist.get("d0")
            dist0 = dist0.cpu().numpy() if dist0 is not None else None
            pre_s = pre_scores.sigmoid().max(-1).values.cpu().numpy()
            l0_s = out_logits[0].sigmoid().max(-1).values.cpu().numpy()
            fin_s = out_logits[-1].sigmoid().max(-1).values.cpu().numpy()
        for bi, p in enumerate(chunk):
            gts = read_gt(Path(args.gt_dir) / (p.stem + ".txt"))
            qcent = enc_q[bi].mean(axis=1)
            qrad = np.linalg.norm(enc_q[bi] - qcent[:, None, :], axis=2).max(axis=1)
            for gt in gts:
                gc = gt["corners"]
                cand = candidate_indices(gc, qcent, qrad, enc_q[bi].shape[0])
                vals = np.array([poly_iou(enc_q[bi][j], gc) for j in cand])
                q = int(cand[int(np.argmax(vals))])
                ie = float(vals.max())
                ip = poly_iou(pre_q[bi][q], gc); il = poly_iou(l0_q[bi][q], gc); iff = poly_iou(fin_q[bi][q], gc)
                pre_b = pre_np[bi][q]; l0_b = l0_np[bi][q]
                gt_diag = np.linalg.norm(gc - gc.mean(0), axis=1).max() * 2
                theta_pre = pre_b[4]; theta_l0 = l0_b[4]
                dtheta = abs((theta_l0 - theta_pre + np.pi / 2) % np.pi - np.pi / 2)
                covered = ie >= 0.5
                cf = {}
                if covered:
                    for mode in ["pre", "l0", "pre_xywh_l0_angle", "l0_xywh_pre_angle"]:
                        b = mix(pre_b, l0_b, mode)
                        qq = xywhr_to_xyxyxyxy(torch.tensor(b[None, :], dtype=torch.float32)).numpy()[0]
                        cf[mode] = float(poly_iou(qq, gc))
                rows.append({
                    "patch": p.stem, "cls": gt["cls"], "short": gt["short"], "q": q,
                    "enc_covered": bool(covered),
                    "ie": ie, "ip": float(ip), "il": float(il), "if": float(iff),
                    "dc": float(np.linalg.norm(pre_b[:2] - l0_b[:2]) / (gt_diag + 1e-9)),
                    "logw": float(np.log((pre_b[2] + 1e-9) / (l0_b[2] + 1e-9))),
                    "logh": float(np.log((pre_b[3] + 1e-9) / (l0_b[3] + 1e-9))),
                    "dtheta": float(dtheta),
                    "cf": cf,
                    "pre_score": float(pre_s[bi][q]), "l0_score": float(l0_s[bi][q]),
                    "fin_score": float(fin_s[bi][q]),
                    "dist": None if dist0 is None else [float(x) for x in dist0[bi][q]],
                })
        done = min(start + len(chunk), len(files))
        if done % (args.batch_size * 20) < args.batch_size or done == len(files):
            print(f"[{done}/{len(files)}] rows={len(rows)}", flush=True)
    h.remove()
    Path(args.out).write_text(json.dumps(rows, ensure_ascii=False))
    print(f"wrote {args.out} rows={len(rows)} shard={args.shard_index}/{args.num_shards}")


if __name__ == "__main__":
    main()
