"""Collect enc_bbox_head / pre_bbox_head / dec_bbox_head[0] absolute boxes.

Standalone, read-only collection: does NOT modify the frozen collect_attn.py or
any existing NPZ. Reuses the exact same model/query/IoU protocol as
collect_attn.py, but saves the missing enc_box (sigmoid(init_refs) =
enc_topk_bbox_unact from deim_decoder.py:967) alongside pre_box/l0_box.

This closes the blind spot: we previously had ie (encoder IoU) but not the
encoder's absolute boxes, and had pre_box but never analysed its size errors.

Output: out/dota_study/q_supplement/enc_pre_box_val.npz
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image

REPO = Path("/mnt/d/cx/thired/deimv2_daod")
sys.path.insert(0, str(REPO))
from engine.core import YAMLConfig  # noqa: E402
from engine.deim.deim_decoder import shifted_norm_to_physical_rad  # noqa: E402

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def preprocess(p, size_hw):
    im = Image.open(p).convert("RGB")
    im = TF.resize(im, list(size_hw))
    return TF.normalize(TF.to_tensor(im), MEAN, STD)


def read_gt(path, size_hw):
    out = []
    for ln in Path(path).read_text(encoding="utf-8", errors="ignore").splitlines():
        t = ln.split()
        if len(t) < 9:
            continue
        try:
            c = np.array([float(v) for v in t[:8]], np.float32).reshape(4, 2)
        except ValueError:
            continue
        e1 = np.linalg.norm(c[1] - c[0])
        e2 = np.linalg.norm(c[2] - c[1])
        w, h = max(e1, e2), min(e1, e2)
        v = (c[1] - c[0]) if e1 >= e2 else (c[2] - c[1])
        theta = float(np.arctan2(v[1], v[0]) % np.pi)
        out.append({"corners": c, "short": float(h),
                    "xywhr_phys": np.array([c[:, 0].mean(), c[:, 1].mean(), w, h, theta], np.float32)})
    return out


def to_quads(box_phys, size_hw):
    from engine.deim.obb_geometry import xywhr_to_xyxyxyxy
    b = box_phys * torch.tensor([size_hw[1], size_hw[0], size_hw[1], size_hw[0], 1.0],
                                device=box_phys.device, dtype=box_phys.dtype)
    return xywhr_to_xyxyxyxy(b).cpu().numpy()


def poly_iou(a, b):
    import cv2
    aa = abs(cv2.contourArea(a.astype(np.float32)))
    bb = abs(cv2.contourArea(b.astype(np.float32)))
    if aa <= 0 or bb <= 0:
        return 0.0
    inter, _ = cv2.intersectConvexConvex(a.astype(np.float32), b.astype(np.float32))
    return float(max(inter, 0.0)) / (aa + bb - max(inter, 0.0) + 1e-9)


def candidates(gt_c, qcent, qrad, nq):
    cen = gt_c.mean(axis=0)
    dist = np.linalg.norm(qcent - cen, axis=1)
    idx = np.where(dist <= qrad + 50)[0]
    return idx if idx.size else np.arange(nq)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/custom_obb/dota15/sp_ft_rep3.yml")
    ap.add_argument("--checkpoint", default="outputs/dota15_sp_ft_rep3/best_stg2.pth")
    ap.add_argument("--img-dir", default="/mnt/d/project_data/public/DOTA-V1.5/split/val_1024/images")
    ap.add_argument("--gt-dir", default="/mnt/d/project_data/public/DOTA-V1.5/split/val_1024/labelTxt")
    ap.add_argument("--out", default="out/dota_study/q_supplement/enc_pre_box_val.npz")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-ie-filter", action="store_true",
                    help="keep ALL GT rows (including ie<0.5) to measure enc_bbox_head failure rate; "
                         "uses all 300 queries for the best-encoder-box search")
    args = ap.parse_args()

    cfg = YAMLConfig(args.config, resume=None)
    if "HGNetv2" in cfg.yaml_cfg:
        cfg.yaml_cfg["HGNetv2"]["pretrained"] = False
    ck = torch.load(str(REPO / args.checkpoint), map_location="cpu")
    state = ck["ema"]["module"] if "ema" in ck else ck["model"]
    cfg.model.load_state_dict(state)
    model = cfg.model.to(args.device).eval()
    dtrans = model.decoder
    inner = dtrans.decoder
    size_hw = tuple(cfg.yaml_cfg["eval_spatial_size"])

    files = sorted(p for p in Path(args.img_dir).iterdir() if p.suffix.lower() in EXTS)
    if args.limit:
        files = files[: args.limit]
    print(f"patches={len(files)}", flush=True)

    rows = []
    for start in range(0, len(files), args.batch_size):
        chunk = files[start:start + args.batch_size]
        x = torch.stack([preprocess(p, size_hw) for p in chunk]).to(args.device)
        with torch.no_grad():
            feats = model.backbone(x)
            enc = model.encoder(feats)
            memory, shapes = dtrans._get_encoder_input(enc)
            init_contents, init_refs, _, _ = dtrans._get_decoder_input(memory, shapes)
            inner.training = True
            out_bboxes, out_logits, out_corners, out_refs, pre_bboxes, pre_scores = inner(
                target=init_contents, ref_points_unact=init_refs, memory=memory,
                spatial_shapes=shapes, dec_bbox_head=dtrans.dec_bbox_head,
                score_head=dtrans.dec_score_head, query_pos_head=dtrans.query_pos_head,
                pre_bbox_head=dtrans.pre_bbox_head, integral=dtrans.integral,
                up=dtrans.up, reg_scale=dtrans.reg_scale, attn_mask=None, dn_meta=None,
                pre_angle_head=dtrans.pre_angle_head, query_angle_head=dtrans.query_angle_head,
                dec_angle_head=dtrans.dec_angle_head,
            )
            inner.training = False

            def phys(b):
                return torch.cat([b[..., :4],
                                  shifted_norm_to_physical_rad(b[..., 4:5])], -1)

            enc_phys = phys(torch.sigmoid(init_refs))
            pre_phys = phys(pre_bboxes)
            l0_phys = phys(out_bboxes[0])
            enc_q = to_quads(enc_phys, size_hw)
            pre_q = to_quads(pre_phys, size_hw)
            l0_q = to_quads(l0_phys, size_hw)
            enc_np = enc_phys.cpu().numpy()
            pre_np = pre_phys.cpu().numpy()
            l0_np = l0_phys.cpu().numpy()

        for bi, p in enumerate(chunk):
            gts = read_gt(Path(args.gt_dir) / (p.stem + ".txt"), size_hw)
            qcent = enc_q[bi].mean(axis=1)
            qrad = np.linalg.norm(enc_q[bi] - qcent[:, None, :], axis=2).max(axis=1)
            for gt in gts:
                if args.no_ie_filter:
                    # search ALL 300 encoder boxes so ie<0.5 rows are kept
                    cand = np.arange(enc_q[bi].shape[0])
                else:
                    cand = candidates(gt["corners"], qcent, qrad, enc_q[bi].shape[0])
                vals = np.array([poly_iou(enc_q[bi][j], gt["corners"]) for j in cand])
                q = int(cand[int(np.argmax(vals))])
                ie = float(vals.max())
                if not args.no_ie_filter and ie < 0.5:
                    continue
                rows.append({
                    "patch": p.stem, "short": gt["short"], "q": np.int32(q),
                    "ie": np.float32(ie),
                    "ip": np.float32(poly_iou(pre_q[bi][q], gt["corners"])),
                    "il": np.float32(poly_iou(l0_q[bi][q], gt["corners"])),
                    "gt_box": gt["xywhr_phys"],
                    "enc_box": enc_np[bi][q],
                    "pre_box": pre_np[bi][q],
                    "l0_box": l0_np[bi][q],
                })
        done = min(start + len(chunk), len(files))
        if done % 400 < args.batch_size or done == len(files):
            print(f"[{done}/{len(files)}] rows={len(rows)}", flush=True)

    out = {k: np.array([r[k] for r in rows], dtype=(object if k == "patch" else np.float32))
           for k in rows[0]}
    out["q"] = np.array([r["q"] for r in rows], np.int32)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **out)
    (Path(args.out).with_suffix(".npz.meta.json")).write_text(
        json.dumps({"rows": len(rows), "patches": len(files),
                    "no_ie_filter": bool(args.no_ie_filter),
                    "note": "enc_box = sigmoid(init_refs) = enc_topk_bbox_unact (L967)"},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {args.out} rows={len(rows)}")


if __name__ == "__main__":
    main()
