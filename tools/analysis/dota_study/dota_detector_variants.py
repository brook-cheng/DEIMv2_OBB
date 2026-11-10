"""Export four detector variants for comparison: encoder-only, pre_bboxes-only, hybrid, FDR baseline."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch
import torchvision.transforms.functional as TF
from PIL import Image

REPO = os.environ.get("DEIM_REPO", "/home/cx/cx_dir/projects/deimv2_daod")
sys.path.insert(0, REPO)
from engine.core import YAMLConfig  # noqa: E402
from engine.deim.deim_decoder import shifted_norm_to_physical_rad  # noqa: E402
from engine.deim.obb_geometry import xywhr_to_xyxyxyxy  # noqa: E402

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
CLASSES = [
    "plane", "baseball-diamond", "bridge", "ground-track-field",
    "small-vehicle", "large-vehicle", "ship", "tennis-court",
    "basketball-court", "storage-tank", "soccer-ball-field", "roundabout",
    "harbor", "swimming-pool", "helicopter", "container-crane",
]
VARIANTS = ["enc", "pre", "hybrid", "base"]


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


def to_quads(boxes, size_hw):
    boxes = torch.cat([boxes[..., :4], shifted_norm_to_physical_rad(boxes[..., 4:])], -1)
    boxes = boxes * torch.tensor([size_hw[1], size_hw[0], size_hw[1], size_hw[0], 1.0],
                                 device=boxes.device, dtype=boxes.dtype)
    return xywhr_to_xyxyxyxy(boxes).cpu().numpy()


def topk_flat(boxes, scores, k):
    """boxes [B,Q,5] pixel; scores [B,Q,C] logits -> top-k class/query detections."""
    B, Q, C = scores.shape
    flat = scores.sigmoid().reshape(B, Q * C)
    s, idx = torch.topk(flat, min(k, Q * C), dim=-1)
    labels = idx % C
    qidx = idx // C
    # boxes are polygon quads [B,Q,4,2]
    gather_idx = qidx[..., None, None].expand(-1, -1, boxes.shape[-2], boxes.shape[-1])
    b = boxes.to(scores.device).gather(1, gather_idx)
    return b.cpu().numpy(), s.cpu().numpy(), labels.cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--img-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    cfg, model = load_model(args.config, args.checkpoint, args.device)
    size_hw = cfg.yaml_cfg["eval_spatial_size"]
    dtrans = model.decoder
    inner = dtrans.decoder
    out_root = Path(args.out_dir)
    for v in VARIANTS:
        (out_root / v).mkdir(parents=True, exist_ok=True)
    handles = {v: {c: open(out_root / v / f"Task1_{c}.txt", "w") for c in CLASSES} for v in VARIANTS}
    files = sorted(p for p in Path(args.img_dir).iterdir() if p.suffix.lower() in IMG_EXTS)
    if args.limit:
        files = files[: args.limit]
    print(f"patches={len(files)}", flush=True)
    thr = 0.01
    for start in range(0, len(files), args.batch_size):
        chunk = files[start:start + args.batch_size]
        x = torch.stack([preprocess(p, size_hw) for p in chunk]).to(args.device)
        with torch.no_grad():
            feats = model.backbone(x)
            enc = model.encoder(feats)
            memory, shapes = dtrans._get_encoder_input(enc)
            # exact encoder top-k path
            anchors = dtrans.anchors
            valid_mask = dtrans.valid_mask
            if anchors.shape[0] == 1 and memory.shape[0] > 1:
                anchors = anchors.repeat(memory.shape[0], 1, 1)
            mem = valid_mask.to(memory.dtype) * memory
            enc_logits = dtrans.enc_score_head(mem)
            scores_tok = enc_logits.max(-1).values
            topk = min(dtrans.num_queries, scores_tok.shape[1])
            _, ind = torch.topk(scores_tok, topk, dim=-1)
            topk_anch = anchors.gather(1, ind.unsqueeze(-1).expand(-1, -1, anchors.shape[-1]))
            topk_mem = mem.gather(1, ind.unsqueeze(-1).expand(-1, -1, mem.shape[-1]))
            ref_unact = dtrans.enc_bbox_head(topk_mem) + topk_anch
            enc_ref = torch.sigmoid(ref_unact)
            enc_box = to_quads(enc_ref, size_hw)
            enc_cls = dtrans.enc_score_head(topk_mem)  # [B,300,16]
            # decoder path
            init_contents, init_refs, _, _ = dtrans._get_decoder_input(memory, shapes)
            inner.training = True
            out_bboxes, out_logits, _, _, pre_bboxes, pre_scores = inner(
                target=init_contents, ref_points_unact=init_refs, memory=memory,
                spatial_shapes=shapes, dec_bbox_head=dtrans.dec_bbox_head,
                score_head=dtrans.dec_score_head, query_pos_head=dtrans.query_pos_head,
                pre_bbox_head=dtrans.pre_bbox_head, integral=dtrans.integral,
                up=dtrans.up, reg_scale=dtrans.reg_scale, attn_mask=None, dn_meta=None,
                pre_angle_head=dtrans.pre_angle_head, query_angle_head=dtrans.query_angle_head,
                dec_angle_head=dtrans.dec_angle_head,
            )
            inner.training = False
            pre_quads = to_quads(pre_bboxes, size_hw)
            l0_quads = to_quads(out_bboxes[0], size_hw)
            fin_quads = to_quads(out_bboxes[-1], size_hw)

        for v in VARIANTS:
            if v == "enc":
                boxes = enc_box
                scores = enc_cls
                n = 300
            elif v == "pre":
                boxes = pre_quads
                scores = pre_scores
                n = 300
            elif v == "hybrid":
                boxes = pre_quads
                scores = out_logits[0]
                n = 300
            else:
                boxes = fin_quads
                scores = out_logits[-1]
                n = 300
            b, s, lab = topk_flat(torch.tensor(boxes), scores, n)
            for bi, p in enumerate(chunk):
                mask = s[bi] > thr
                for la, sc, poly in zip(lab[bi][mask], s[bi][mask], b[bi][mask]):
                    name = CLASSES[int(la)]
                    handles[v][name].write(f"{p.stem} {sc:.6f} " +
                                           " ".join(f"{x:.2f}" for x in poly.reshape(-1)) + "\n")
        done = min(start + len(chunk), len(files))
        if done % (args.batch_size * 20) < args.batch_size or done == len(files):
            print(f"[{done}/{len(files)}]", flush=True)
    for v in VARIANTS:
        for f in handles[v].values():
            f.close()
    print("done", out_root)


if __name__ == "__main__":
    main()
