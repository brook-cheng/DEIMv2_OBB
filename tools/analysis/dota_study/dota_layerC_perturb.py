"""Layer C perturbation: apparent-scale and geometry transforms on DOTA val patches.

Writes transformed patches' GT and Task1 predictions per variant, so that the
existing Layer A evaluator can compute AP for each variant.
"""
from __future__ import annotations

import argparse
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


def read_labels(path):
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
        out.append([np.array(coords, np.float32).reshape(4, 2), parts[8], diff])
    return out


def transform_scale(img, labels, s, size=1024):
    h, w = img.shape[:2]
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.zeros((h, w, 3), np.uint8)
    if nw > w or nh > h:
        rx0 = max(0, (nw - w) // 2)
        ry0 = max(0, (nh - h) // 2)
        canvas = np.ascontiguousarray(resized[ry0:ry0 + h, rx0:rx0 + w])
    else:
        x0, y0 = (w - nw) // 2, (h - nh) // 2
        canvas[y0:y0 + nh, x0:x0 + nw] = resized
    out = []
    for corners, cls, diff in labels:
        c2 = (corners - np.array([w / 2, h / 2], np.float32)) * s + np.array([w / 2, h / 2], np.float32)
        if np.all(c2 >= 1) and np.all(c2 <= size - 2):
            out.append([c2, cls, diff])
    return canvas, out


def transform_geo(img, labels, kind):
    if kind == "rot90":
        timg = np.ascontiguousarray(np.rot90(img, k=1))  # CCW
        def t(c):
            return np.stack([c[:, 1], (img.shape[0] - 1) - c[:, 0]], -1)
    elif kind == "rot180":
        timg = np.ascontiguousarray(np.rot90(img, k=2))
        def t(c):
            return np.stack([(img.shape[1] - 1) - c[:, 0], (img.shape[0] - 1) - c[:, 1]], -1)
    elif kind == "flip_h":
        timg = np.ascontiguousarray(img[:, ::-1])
        def t(c):
            return np.stack([(img.shape[1] - 1) - c[:, 0], c[:, 1]], -1)
    elif kind == "flip_v":
        timg = np.ascontiguousarray(img[::-1])
        def t(c):
            return np.stack([c[:, 0], (img.shape[0] - 1) - c[:, 1]], -1)
    else:
        raise ValueError(kind)
    out = [[t(c).astype(np.float32), cls, diff] for c, cls, diff in labels]
    return timg, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--img-dir", required=True)
    ap.add_argument("--gt-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--mode", choices=["scale", "geo"], required=True)
    ap.add_argument("--variants", required=True, help="comma list, e.g. 0.5,0.75,1.25,1.5 or rot90,rot180,flip_h,flip_v")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    cfg, model = load_model(args.config, args.checkpoint, args.device)
    size_hw = cfg.yaml_cfg["eval_spatial_size"]
    size = size_hw[0]
    files = sorted(p for p in Path(args.img_dir).iterdir() if p.suffix.lower() in IMG_EXTS)
    if args.limit:
        files = files[: args.limit]

    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    for v in variants:
        root = Path(args.out_dir) / v
        (root / "task1").mkdir(parents=True, exist_ok=True)
        (root / "gt").mkdir(parents=True, exist_ok=True)
    handles = {v: {c: open(Path(args.out_dir) / v / "task1" / f"Task1_{c}.txt", "w") for c in CLASSES}
               for v in variants}
    batch_imgs = {v: [] for v in variants}
    batch_meta = {v: [] for v in variants}

    def flush(v):
        if not batch_imgs[v]:
            return
        imgs = torch.stack([TF.normalize(TF.to_tensor(im), IMAGENET_MEAN, IMAGENET_STD)
                            for im in batch_imgs[v]]).to(args.device)
        with torch.no_grad():
            out = model(imgs)
        boxes = out["pred_boxes"] * torch.tensor([size, size, size, size, 1.0],
                                                 device=out["pred_boxes"].device, dtype=out["pred_boxes"].dtype)
        scores = out["pred_logits"].sigmoid()
        top_scores, top_idx = torch.topk(scores.flatten(1), 300, dim=-1)
        labels = top_idx % scores.shape[-1]
        qidx = top_idx // scores.shape[-1]
        b = boxes.gather(1, qidx.unsqueeze(-1).expand(-1, -1, 5)).cpu().numpy()
        lab = labels.cpu().numpy(); sc = top_scores.cpu().numpy()
        for bi, stem in enumerate(batch_meta[v]):
            mask = sc[bi] > 0.05
            corners = xywhr_to_xyxyxyxy(torch.tensor(b[bi], dtype=torch.float32)).numpy()
            for la, s, poly in zip(lab[bi][mask], sc[bi][mask], corners[mask]):
                name = CLASSES[int(la)]
                handles[v][name].write(f"{stem} {s:.6f} " + " ".join(f"{x:.2f}" for x in poly.reshape(-1)) + "\n")
        batch_imgs[v].clear(); batch_meta[v].clear()

    for fi, path in enumerate(files):
        img = cv2.imread(str(path))
        labels = read_labels(Path(args.gt_dir) / (path.stem + ".txt"))
        for v in variants:
            if args.mode == "scale":
                timg, tlabels = transform_scale(img, labels, float(v), size)
            else:
                timg, tlabels = transform_geo(img, labels, v)
            # write GT
            lines = []
            for corners, cls, diff in tlabels:
                lines.append(" ".join(f"{x:.2f}" for x in corners.reshape(-1)) + f" {cls} {diff}")
            (Path(args.out_dir) / v / "gt" / (path.stem + ".txt")).write_text("\n".join(lines) + "\n")
            batch_imgs[v].append(timg); batch_meta[v].append(path.stem)
            if len(batch_imgs[v]) >= args.batch_size:
                flush(v)
        for v in variants:
            flush(v)
        if fi % 200 == 0:
            print(f"[{fi}/{len(files)}]", flush=True)

    for v in variants:
        for f in handles[v].values():
            f.close()
    print(f"done variants={variants} patches={len(files)} -> {args.out_dir}")


if __name__ == "__main__":
    main()
