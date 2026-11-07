"""Grad-CAM / feature attribution probe on DOTA val (backbone + neck levels).

For selected (patch, class) targets, back-propagates the class logit of the best
matching query and computes Grad-CAM for every backbone/encoder feature level.
Metrics: energy ratio inside GT, pointing accuracy, CAM mass fraction, CAM-IoU.
Visual heatmaps are saved for a small stratified subset.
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
PRIORITY = ["small-vehicle", "container-crane", "ship", "bridge", "basketball-court",
            "helicopter", "storage-tank", "roundabout", "swimming-pool",
            "plane", "tennis-court", "large-vehicle", "harbor"]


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


def read_gt(path: Path):
    out = []
    for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = ln.split()
        if len(parts) < 9:
            continue
        try:
            coords = [float(v) for v in parts[:8]]
        except ValueError:
            continue
        diff = int(parts[9]) if len(parts) > 9 and parts[9].isdigit() else 0
        out.append({"corners": np.array(coords, np.float32).reshape(4, 2),
                    "cls": parts[8], "difficult": diff})
    return out


def poly_iou(a, b):
    aa = abs(cv2.contourArea(a)); ab = abs(cv2.contourArea(b))
    if aa <= 0 or ab <= 0:
        return 0.0
    inter, _ = cv2.intersectConvexConvex(a, b)
    return max(float(inter), 0.0) / (aa + ab - max(float(inter), 0.0) + 1e-9)


def cam_metrics(cam, gt_corners, thr=0.5):
    h, w = cam.shape
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [gt_corners.astype(np.int32)], 1)
    inside = cam[mask > 0]
    outside = cam[mask == 0]
    total = float(cam.sum()) + 1e-9
    mass_in = float(cam[mask > 0].sum()) / total
    # pointing: max response location inside GT
    yx = np.unravel_index(int(np.argmax(cam)), cam.shape)
    pointing = 1.0 if mask[yx] > 0 else 0.0
    # CAM-IoU at normalized threshold
    region = (cam >= cam.max() * thr).astype(np.uint8)
    inter = int((region & mask).sum()); union = int((region | mask).sum())
    return {"energy_in": float(inside.mean()), "energy_out": float(outside.mean()),
            "energy_ratio": float(inside.mean() / (outside.mean() + 1e-9)),
            "mass_in": mass_in, "pointing": pointing,
            "cam_iou": inter / max(union, 1)}


def save_vis(image_path, gt_corners, cam, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    im = np.array(Image.open(image_path).convert("RGB"))
    fig, ax = plt.subplots(1, 2, figsize=(12, 6))
    ax[0].imshow(im); ax[0].set_title("patch + GT"); ax[0].axis("off")
    ax[0].plot(*np.vstack([gt_corners, gt_corners[:1]]).T, color="lime", lw=2)
    ax[1].imshow(im); ax[1].imshow(cam, cmap="jet", alpha=0.55); ax[1].axis("off")
    ax[1].set_title("Grad-CAM")
    fig.tight_layout(); fig.savefig(out_path, dpi=110); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--img-dir", required=True)
    ap.add_argument("--gt-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--per-class", type=int, default=150)
    ap.add_argument("--vis-per-class", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    (out_dir / "vis").mkdir(parents=True, exist_ok=True)
    cfg, model = load_model(args.config, args.checkpoint, args.device)
    size_hw = cfg.yaml_cfg["eval_spatial_size"]

    # gather targets: for each priority class, up to per-class patches
    all_files = sorted(p for p in Path(args.img_dir).iterdir() if p.suffix.lower() in IMG_EXTS)
    targets = []
    rng = np.random.default_rng(0)
    for c in PRIORITY:
        with_cls = []
        for p in all_files:
            gts = read_gt(Path(args.gt_dir) / (p.stem + ".txt"))
            if any(g["cls"] == c and not g["difficult"] for g in gts):
                with_cls.append(p)
        if not with_cls:
            continue
        idx = np.arange(len(with_cls))
        if len(idx) > args.per_class:
            idx = np.sort(rng.choice(idx, args.per_class, replace=False))
        for j in idx:
            targets.append((with_cls[j], c))
    if args.limit:
        targets = targets[: args.limit]
    print(f"targets={len(targets)}", flush=True)

    store = {}
    def cap(name):
        def hook(module, inp, out):
            if isinstance(out, (list, tuple)):
                store[name] = [t if torch.is_tensor(t) else t for t in out]
            else:
                store[name] = [out]
        return hook
    model.backbone.register_forward_hook(cap("backbone"))
    model.encoder.register_forward_hook(cap("encoder"))

    rows = []
    vis_count = Counter()
    for ti, (p, target_cls) in enumerate(targets):
        gts = read_gt(Path(args.gt_dir) / (p.stem + ".txt"))
        cand = [g for g in gts if g["cls"] == target_cls and not g["difficult"]]
        if not cand:
            continue
        # largest GT of the target class
        gt = max(cand, key=lambda g: abs(cv2.contourArea(g["corners"])))
        x = preprocess(p, size_hw).unsqueeze(0).to(args.device)
        x.requires_grad_(True)
        store.clear()
        out = model(x)
        logits = out["pred_logits"][0]          # [Q,C]
        boxes = out["pred_boxes"][0].detach().cpu()
        boxes_px = boxes * torch.tensor([size_hw[1], size_hw[0], size_hw[1], size_hw[0], 1.0])
        corners = xywhr_to_xyxyxyxy(boxes_px).numpy()
        ious = [poly_iou(corners[q], gt["corners"]) for q in range(corners.shape[0])]
        q = int(np.argmax(ious))
        cls_idx = CLASSES.index(target_cls)
        score = logits[q, cls_idx]
        feats = []
        names = []
        for name in ("backbone", "encoder"):
            for li, t in enumerate(store.get(name, [])):
                if torch.is_tensor(t) and t.requires_grad:
                    feats.append(t); names.append(f"{name}_{li}")
        if not feats:
            continue
        grads = torch.autograd.grad(score, feats, allow_unused=True, retain_graph=False)
        rec = {"patch": p.stem, "class": target_cls, "query": q, "iou": float(ious[q]),
               "levels": {}}
        for name, f, g in zip(names, feats, grads):
            if g is None:
                continue
            # feature map [1,C,H,W]
            w = g.mean(dim=(2, 3), keepdim=True)
            cam = torch.relu((w * f).sum(dim=1))[0].detach().cpu().numpy()
            if cam.max() > 0:
                cam = cam / cam.max()
            cam = cv2.resize(cam, (size_hw[1], size_hw[0]))
            rec["levels"][name] = cam_metrics(cam, gt["corners"])
            if vis_count[target_cls] < args.vis_per_class and name.endswith("_0"):
                save_vis(p, gt["corners"], cam, out_dir / "vis" / f"{target_cls}_{p.stem}_{name}.png")
                vis_count[target_cls] += 1
        rows.append(rec)
        if ti % 50 == 0:
            print(f"[{ti}/{len(targets)}] {p.stem} {target_cls} iou={ious[q]:.2f}", flush=True)

    # aggregate by class and level
    agg = defaultdict(lambda: defaultdict(list))
    for r in rows:
        for name, m in r["levels"].items():
            agg[r["class"]][name].append(m)
    summary = {}
    for c, lv in agg.items():
        summary[c] = {}
        for name, ms in lv.items():
            summary[c][name] = {
                "n": len(ms),
                "energy_ratio": float(np.mean([x["energy_ratio"] for x in ms])),
                "mass_in": float(np.mean([x["mass_in"] for x in ms])),
                "pointing": float(np.mean([x["pointing"] for x in ms])),
                "cam_iou": float(np.mean([x["cam_iou"] for x in ms])),
            }
    (out_dir / "gradcam_metrics.json").write_text(json.dumps({"rows": rows, "summary": summary},
                                                             ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"done: {len(rows)} targets; wrote {out_dir}", flush=True)


if __name__ == "__main__":
    main()
