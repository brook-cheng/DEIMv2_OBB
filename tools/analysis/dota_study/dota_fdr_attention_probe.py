"""L0 attention-boundary probe: per-GT stage norms and cosines for E1.5."""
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
    ck = torch.load(ckpt, map_location="cpu")
    cfg.model.load_state_dict(ck["ema"]["module"])
    return cfg, cfg.model.to(device).eval()


def preprocess(path, size_hw):
    im = Image.open(path).convert("RGB"); im = TF.resize(im, list(size_hw))
    return TF.normalize(TF.to_tensor(im), MEAN, STD)


def read_gt(path, size_hw):
    out = []
    for ln in Path(path).read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = ln.split()
        if len(parts) < 9: continue
        try: coords = [float(v) for v in parts[:8]]
        except ValueError: continue
        diff = int(parts[9]) if len(parts) > 9 and parts[9].isdigit() else 0
        if diff: continue
        c = np.array(coords, np.float32).reshape(4, 2)
        e1 = np.linalg.norm(c[1] - c[0]); e2 = np.linalg.norm(c[3] - c[0])
        w, h = (e1, e2) if e1 >= e2 else (e2, e1)
        v = c[1] - c[0] if e1 >= e2 else c[3] - c[0]
        theta = float(np.arctan2(v[1], v[0]) % np.pi)
        out.append({"corners": c, "cls": parts[8], "short": float(min(w, h)),
                    "xywhr": np.array([c[:,0].mean()/size_hw[1], c[:,1].mean()/size_hw[0],
                                       w/size_hw[1], h/size_hw[0], theta], np.float32)})
    return out


def poly_iou(a, b):
    aa = abs(cv2.contourArea(a)); bb = abs(cv2.contourArea(b))
    if aa <= 0 or bb <= 0: return 0.0
    inter, _ = cv2.intersectConvexConvex(a, b)
    return max(float(inter), 0.0) / (aa + bb - max(float(inter), 0.0) + 1e-9)


def center_radius(c):
    m = c.mean(0); return m, np.linalg.norm(c - m, axis=1).max()


def candidates(gc, centers, radii, n):
    c, r = center_radius(gc)
    idx = np.where(np.linalg.norm(centers - c, axis=1) <= (r + radii))[0]
    return idx if idx.size else np.arange(n)


def to_quads(box_phys, size_hw):
    b = box_phys * torch.tensor([size_hw[1], size_hw[0], size_hw[1], size_hw[0], 1.0],
                                device=box_phys.device, dtype=box_phys.dtype)
    return xywhr_to_xyxyxyxy(b).cpu().numpy()


def cos(a, b):
    return np.sum(a * b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True); ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--img-dir", required=True); ap.add_argument("--gt-dir", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--shard-index", type=int, default=0); ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    cfg, model = load_model(args.config, args.checkpoint, args.device)
    size_hw = cfg.yaml_cfg["eval_spatial_size"]
    dtrans = model.decoder; inner = dtrans.decoder
    layer = inner.layers[0]; cap = {}

    def save(name):
        def fn(m, i, o):
            cap[name] = (o[0] if isinstance(o, tuple) else o).detach()
        return fn

    handles = [
        layer.register_forward_pre_hook(lambda m, a: cap.__setitem__("lin", a[0].detach())),
        layer.self_attn.register_forward_hook(save("sa")),
        layer.norm1.register_forward_hook(save("n1")),
        layer.cross_attn.register_forward_hook(save("ca")),
        layer.norm3.register_forward_hook(save("n3")),
    ]
    if hasattr(layer, "gateway"):
        handles.append(layer.gateway.register_forward_hook(save("gw")))

    files = sorted(p for p in Path(args.img_dir).iterdir() if p.suffix.lower() in IMG_EXTS)
    if args.limit:
        files = files[: args.limit]
    if args.num_shards > 1:
        files = [p for i, p in enumerate(files) if i % args.num_shards == args.shard_index]
    print("patches", len(files), "shard", args.shard_index, "/", args.num_shards, flush=True)
    rows = []
    for start in range(0, len(files), args.batch_size):
        chunk = files[start:start + args.batch_size]
        x = torch.stack([preprocess(p, size_hw) for p in chunk]).to(args.device)
        with torch.no_grad():
            feats = model.backbone(x); enc = model.encoder(feats)
            memory, shapes = dtrans._get_encoder_input(enc)
            init_contents, init_refs, _, _ = dtrans._get_decoder_input(memory, shapes)
            cap.clear()
            inner.training = True
            out_bboxes, out_logits, out_corners, out_refs, pre_bboxes, pre_scores = inner(
                target=init_contents, ref_points_unact=init_refs, memory=memory, spatial_shapes=shapes,
                dec_bbox_head=dtrans.dec_bbox_head, score_head=dtrans.dec_score_head,
                query_pos_head=dtrans.query_pos_head, pre_bbox_head=dtrans.pre_bbox_head,
                integral=dtrans.integral, up=dtrans.up, reg_scale=dtrans.reg_scale,
                attn_mask=None, dn_meta=None, pre_angle_head=dtrans.pre_angle_head,
                query_angle_head=dtrans.query_angle_head, dec_angle_head=dtrans.dec_angle_head)
            inner.training = False
            enc_phys = torch.cat([torch.sigmoid(init_refs)[..., :4],
                                  shifted_norm_to_physical_rad(torch.sigmoid(init_refs)[..., 4:5])], -1)
            pre_phys = torch.cat([pre_bboxes[..., :4],
                                  shifted_norm_to_physical_rad(pre_bboxes[..., 4:5])], -1)
            l0_phys = torch.cat([out_bboxes[0][..., :4],
                                 shifted_norm_to_physical_rad(out_bboxes[0][..., 4:5])], -1)
            enc_q = to_quads(enc_phys, size_hw); pre_q = to_quads(pre_phys, size_hw); l0_q = to_quads(l0_phys, size_hw)
            stages = {k: v.cpu().numpy() for k, v in cap.items()}

        for bi, p in enumerate(chunk):
            gts = read_gt(Path(args.gt_dir) / (p.stem + ".txt"), size_hw)
            qcent = enc_q[bi].mean(1); qrad = np.linalg.norm(enc_q[bi] - qcent[:, None], axis=2).max(1)
            for gt in gts:
                cand = candidates(gt["corners"], qcent, qrad, enc_q[bi].shape[0])
                vals = np.array([poly_iou(enc_q[bi][j], gt["corners"]) for j in cand])
                q = int(cand[int(np.argmax(vals))]); ie = float(vals.max())
                if ie < 0.5: continue
                d = {k: stages[k][bi][q] for k in stages}
                lin, sa, n1, ca, n3 = d["lin"], d["sa"], d["n1"], d["ca"], d["n3"]
                gw = d.get("gw")
                item = {"patch": p.stem, "cls": gt["cls"], "short": gt["short"], "q": q,
                        "ie": ie, "ip": float(poly_iou(pre_q[bi][q], gt["corners"])),
                        "il": float(poly_iou(l0_q[bi][q], gt["corners"])),
                        "n_lin": float(np.linalg.norm(lin)), "n_sa": float(np.linalg.norm(sa)),
                        "n_n1": float(np.linalg.norm(n1)), "n_ca": float(np.linalg.norm(ca)),
                        "n_n3": float(np.linalg.norm(n3)),
                        "cos_lin_sa": float(cos(lin, sa)), "cos_lin_n1": float(cos(lin, n1)),
                        "cos_n1_ca": float(cos(n1, ca)), "cos_n1_n3": float(cos(n1, n3)),
                        "cos_ca_n3": float(cos(ca, n3)),
                        "cos_n1_ca": float(cos(n1, ca))}
                if gw is not None:
                    item["n_gw"] = float(np.linalg.norm(gw)); item["cos_ca_gw"] = float(cos(ca, gw)); item["cos_gw_n3"] = float(cos(gw, n3))
                rows.append(item)
        done = min(start + len(chunk), len(files))
        if done % (args.batch_size * 20) < args.batch_size or done == len(files):
            print(f"[{done}/{len(files)}] rows={len(rows)}", flush=True)

    for h in handles: h.remove()
    meta = {k: np.array([r[k] for r in rows], np.float32) for k in rows[0] if k not in ("patch", "cls")}
    meta["patch"] = np.array([r["patch"] for r in rows], dtype=object)
    meta["cls"] = np.array([r["cls"] for r in rows], dtype=object)
    np.savez_compressed(args.out, **meta)
    Path(args.out + ".summary.json").write_text(json.dumps({"rows": len(rows)}), encoding="utf-8")
    print("wrote", args.out, "rows", len(rows))


if __name__ == "__main__":
    main()
