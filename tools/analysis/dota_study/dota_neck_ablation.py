"""Neck level ablation: zero one encoder level at a time and export Task1 predictions.

Runs the same checkpoint with backbone+encoder computed once per batch and the
decoder run for: baseline, zero-level0, zero-level1, zero-level2.
No training, no weight changes.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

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
    w, h = im.size
    im = TF.resize(im, list(size_hw))
    x = TF.normalize(TF.to_tensor(im), IMAGENET_MEAN, IMAGENET_STD)
    return x, (w, h)


def write_task1(out_dirs, patch, labels, boxes, scores, names, thr=0.05):
    labels = labels.detach().cpu()
    boxes = boxes.detach().cpu()
    scores = scores.detach().cpu()
    mask = scores > thr
    corners = xywhr_to_xyxyxyxy(boxes).numpy()
    labels = labels.numpy(); scores = scores.numpy()
    for lab, sc, poly in zip(labels[mask], scores[mask], corners[mask]):
        name = names[int(lab)]
        coords = " ".join(f"{v:.2f}" for v in poly.reshape(-1).tolist())
        out_dirs[name].write(f"{patch} {sc:.6f} {coords}\n")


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

    out_root = Path(args.out_dir)
    variants = ["base", "zero_l0", "zero_l1", "zero_l2"]
    handles = {v: {} for v in variants}
    for v in variants:
        d = out_root / v
        d.mkdir(parents=True, exist_ok=True)
        for c in CLASSES:
            handles[v][c] = open(d / f"Task1_{c}.txt", "w")

    cfg, model = load_model(args.config, args.checkpoint, args.device)
    size_hw = cfg.yaml_cfg["eval_spatial_size"]
    dtrans = model.decoder
    files = sorted(p for p in Path(args.img_dir).iterdir() if p.suffix.lower() in IMG_EXTS)
    if args.limit:
        files = files[: args.limit]
    print(f"patches={len(files)} size={size_hw}", flush=True)

    t0 = time.time()
    for start in range(0, len(files), args.batch_size):
        chunk = files[start:start + args.batch_size]
        imgs = torch.stack([preprocess(p, size_hw)[0] for p in chunk]).to(args.device)
        with torch.no_grad():
            feats = model.backbone(imgs)
            enc = model.encoder(feats)
            for vi, v in enumerate(variants):
                enc_mod = enc
                if v != "base":
                    lvl = int(v[-1])
                    enc_mod = [t.clone() for t in enc]
                    enc_mod[lvl] = torch.zeros_like(enc_mod[lvl])
                out = dtrans(enc_mod)
                logits = out["pred_logits"]  # [B,Q,C]
                boxes = out["pred_boxes"]    # [B,Q,5] normalized
                boxes = boxes * torch.tensor(
                    [size_hw[1], size_hw[0], size_hw[1], size_hw[0], 1.0],
                    device=boxes.device, dtype=boxes.dtype)
                scores = logits.sigmoid()
                top_scores, top_idx = torch.topk(scores.flatten(1), 300, dim=-1)
                labels = top_idx % scores.shape[-1]
                qidx = top_idx // scores.shape[-1]
                b = boxes.gather(1, qidx.unsqueeze(-1).expand(-1, -1, 5))
                for bi, p in enumerate(chunk):
                    write_task1(handles[v], p.stem, labels[bi], b[bi], top_scores[bi], CLASSES)
        done = min(start + len(chunk), len(files))
        if done % (args.batch_size * 10) < args.batch_size or done == len(files):
            print(f"[{done}/{len(files)}] {done/max(time.time()-t0,1e-6):.1f} img/s", flush=True)

    for v in variants:
        for f in handles[v].values():
            f.close()
    print(f"done in {time.time()-t0:.0f}s -> {out_root}", flush=True)


if __name__ == "__main__":
    main()
