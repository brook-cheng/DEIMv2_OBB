"""FDR three-site probe: capture pre_bboxes, pred_corners, distance, ref_phys, L0 and GT boxes.

Saves one .npz per shard, with rows only for encoder-covered GT (C_enc).
"""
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

REPO = os.environ.get("DEIM_REPO", "/home/cx/cx_dir/projects/deimv2_daod")
sys.path.insert(0, REPO)
from engine.core import YAMLConfig  # noqa: E402
from engine.deim.deim_decoder import shifted_norm_to_physical_rad  # noqa: E402
from engine.deim.dfine_utils import weighting_function  # noqa: E402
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


def read_gt(path, size_hw):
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
        theta = float(np.arctan2(v[1], v[0]) % np.pi)
        cx = float(c[:, 0].mean()); cy = float(c[:, 1].mean())
        out.append({
            "corners": c, "cls": parts[8], "short": float(min(w, h)),
            "xywhr_phys": np.array([cx / size_hw[1], cy / size_hw[0],
                                    w / size_hw[1], h / size_hw[0], theta], np.float32),
        })
    return out


def poly_iou(a, b):
    aa = abs(cv2.contourArea(a)); ab = abs(cv2.contourArea(b))
    if aa <= 0 or ab <= 0:
        return 0.0
    inter, _ = cv2.intersectConvexConvex(a, b)
    return max(float(inter), 0.0) / (aa + ab - max(float(inter), 0.0) + 1e-9)


def center_radius(corners):
    c = corners.mean(axis=0)
    r = np.linalg.norm(corners - c[None, :], axis=1).max()
    return c, r


def candidate_indices(gt_corners, centers, radii, nc):
    gc, gr = center_radius(gt_corners)
    d = np.linalg.norm(centers - gc, axis=1)
    idx = np.where(d <= gr + radii)[0]
    return idx if idx.size else np.arange(nc)


def to_quads(boxes_phys, size_hw):
    boxes = boxes_phys * torch.tensor([size_hw[1], size_hw[0], size_hw[1], size_hw[0], 1.0],
                                      device=boxes_phys.device, dtype=boxes_phys.dtype)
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
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--min-enc-iou", type=float, default=0.5,
                    help="save GT rows with encoder IoU >= this threshold")
    args = ap.parse_args()
    if args.num_shards < 1 or not (0 <= args.shard_index < args.num_shards):
        raise SystemExit("invalid shard")

    cfg, model = load_model(args.config, args.checkpoint, args.device)
    size_hw = cfg.yaml_cfg["eval_spatial_size"]
    dtrans = model.decoder; inner = dtrans.decoder

    captured = {}
    def dist_hook(module, inp, out):
        if "d0" not in captured:
            captured["d0"] = out.detach()
    h = dtrans.integral.register_forward_hook(dist_hook)
    project = weighting_function(dtrans.reg_max, dtrans.up, dtrans.reg_scale).detach().cpu().numpy()

    files = sorted(p for p in Path(args.img_dir).iterdir() if p.suffix.lower() in IMG_EXTS)
    if args.limit:
        files = files[: args.limit]
    if args.num_shards > 1:
        files = [p for i, p in enumerate(files) if i % args.num_shards == args.shard_index]
    print(f"patches={len(files)} shard={args.shard_index}/{args.num_shards}", flush=True)

    rows = []
    for start in range(0, len(files), args.batch_size):
        chunk = files[start:start + args.batch_size]
        x = torch.stack([preprocess(p, size_hw) for p in chunk]).to(args.device)
        with torch.no_grad():
            feats = model.backbone(x); enc = model.encoder(feats)
            memory, shapes = dtrans._get_encoder_input(enc)
            init_contents, init_refs, _, _ = dtrans._get_decoder_input(memory, shapes)
            captured.clear()
            inner.training = True
            out_bboxes, out_logits, out_corners, out_refs, pre_bboxes, pre_scores = inner(
                target=init_contents, ref_points_unact=init_refs, memory=memory, spatial_shapes=shapes,
                dec_bbox_head=dtrans.dec_bbox_head, score_head=dtrans.dec_score_head,
                query_pos_head=dtrans.query_pos_head, pre_bbox_head=dtrans.pre_bbox_head,
                integral=dtrans.integral, up=dtrans.up, reg_scale=dtrans.reg_scale,
                attn_mask=None, dn_meta=None, pre_angle_head=dtrans.pre_angle_head,
                query_angle_head=dtrans.query_angle_head, dec_angle_head=dtrans.dec_angle_head,
            )
            inner.training = False
            enc_phys = torch.cat([torch.sigmoid(init_refs)[..., :4],
                                  shifted_norm_to_physical_rad(torch.sigmoid(init_refs)[..., 4:5])], -1)
            pre_phys = torch.cat([pre_bboxes[..., :4],
                                  shifted_norm_to_physical_rad(pre_bboxes[..., 4:5])], -1)
            l0_phys = torch.cat([out_bboxes[0][..., :4],
                                 shifted_norm_to_physical_rad(out_bboxes[0][..., 4:5])], -1)
            enc_q = to_quads(enc_phys, size_hw)
            pre_q = to_quads(pre_phys, size_hw)
            l0_q = to_quads(l0_phys, size_hw)
            pre_np = pre_phys.cpu().numpy(); l0_np = l0_phys.cpu().numpy()
            dist0 = captured.get("d0")
            if dist0 is None:
                raise RuntimeError("Integral hook did not fire")
            dist_np = dist0.cpu().numpy()
            corners_np = out_corners[0].cpu().numpy()  # [B,300,165]
            pc = corners_np.reshape(corners_np.shape[0], corners_np.shape[1], 5, 33)
            pre_s = pre_scores.sigmoid().max(-1).values.cpu().numpy()
            l0_s = out_logits[0].sigmoid().max(-1).values.cpu().numpy()

        for bi, p in enumerate(chunk):
            gts = read_gt(Path(args.gt_dir) / (p.stem + ".txt"), size_hw)
            qcent = enc_q[bi].mean(axis=1)
            qrad = np.linalg.norm(enc_q[bi] - qcent[:, None, :], axis=2).max(axis=1)
            for gt in gts:
                cand = candidate_indices(gt["corners"], qcent, qrad, enc_q[bi].shape[0])
                vals = np.array([poly_iou(enc_q[bi][j], gt["corners"]) for j in cand])
                q = int(cand[int(np.argmax(vals))])
                ie = float(vals.max())
                if ie < args.min_enc_iou:
                    continue
                ip = poly_iou(pre_q[bi][q], gt["corners"])
                il = poly_iou(l0_q[bi][q], gt["corners"])
                rows.append({
                    "patch": p.stem, "cls": gt["cls"], "short": gt["short"], "q": q,
                    "ie": ie, "ip": float(ip), "il": float(il),
                    "pre_box": pre_np[bi][q], "l0_box": l0_np[bi][q],
                    "gt_box": gt["xywhr_phys"],
                    "ref_phys": pre_np[bi][q],
                    "distance": dist_np[bi][q],
                    "pred_corners": pc[bi][q],
                    "pre_score": float(pre_s[bi][q]),
                    "l0_score": float(l0_s[bi][q]),
                })
        done = min(start + len(chunk), len(files))
        if done % (args.batch_size * 20) < args.batch_size or done == len(files):
            print(f"[{done}/{len(files)}] rows={len(rows)}", flush=True)

    h.remove()
    # pack to npz
    meta = {
        "patches": np.array([r["patch"] for r in rows], dtype=object),
        "cls": np.array([r["cls"] for r in rows], dtype=object),
        "short": np.array([r["short"] for r in rows], np.float32),
        "q": np.array([r["q"] for r in rows], np.int32),
        "ie": np.array([r["ie"] for r in rows], np.float32),
        "ip": np.array([r["ip"] for r in rows], np.float32),
        "il": np.array([r["il"] for r in rows], np.float32),
        "pre_box": np.array([r["pre_box"] for r in rows], np.float32),
        "l0_box": np.array([r["l0_box"] for r in rows], np.float32),
        "gt_box": np.array([r["gt_box"] for r in rows], np.float32),
        "ref_phys": np.array([r["ref_phys"] for r in rows], np.float32),
        "distance": np.array([r["distance"] for r in rows], np.float32),
        "pred_corners": np.array([r["pred_corners"] for r in rows], np.float32),
        "pre_score": np.array([r["pre_score"] for r in rows], np.float32),
        "l0_score": np.array([r["l0_score"] for r in rows], np.float32),
        "project": project.astype(np.float32),
        "reg_scale": np.array([float(dtrans.reg_scale.cpu())], np.float32),
        "reg_max": np.array([int(dtrans.reg_max)], np.int32),
    }
    np.savez_compressed(args.out, **meta)
    summary = {"patches": len(files), "rows": len(rows), "shard": args.shard_index,
               "num_shards": args.num_shards, "out": args.out}
    Path(args.out + ".summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"wrote {args.out} rows={len(rows)}", flush=True)


if __name__ == "__main__":
    main()
