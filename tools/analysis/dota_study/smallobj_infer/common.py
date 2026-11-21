"""Shared utilities for non-training small-object inference experiments.

All experiments in this folder are INFERENCE-ONLY: the same frozen checkpoint
(`outputs/dota15_sp_ft_rep3/best_stg2.pth`, EMA weights) and the same config
(`configs/custom_obb/dota15/sp_ft_rep3.yml`) are used; nothing is trained and no
model weights/structure are modified.

Protocol (frozen for the whole phase):
  * input: val_1024 patches, stretch-resized to eval_spatial_size (1024x1024),
    ImageNet normalization (same as training/val dataloader);
  * predictions: deploy postprocessor, up to 300 queries per patch, saved in
    patch pixel coordinates (cx,cy,w,h,theta), theta in [0,pi);
  * saved score threshold: 0.01 (evaluation re-thresholds internally; export to
    DOTA Task1 uses 0.05);
  * batch size 4 for the baseline (all methods must record their effective
    batch/view count).
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image

REPO = Path("/mnt/d/cx/thired/deimv2_daod")
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
VAL_IMG_DIR = Path("/mnt/d/project_data/public/DOTA-V1.5/split/val_1024/images")
VAL_PATCH_GT = Path("/mnt/d/project_data/public/DOTA-V1.5/split/val_1024/labelTxt")
VAL_ORIG_GT = Path("/mnt/d/project_data/public/DOTA-V1.5/val/labelTxt-v1.5")
DEFAULT_CFG = REPO / "configs/custom_obb/dota15/sp_ft_rep3.yml"
DEFAULT_CKPT = REPO / "outputs/dota15_sp_ft_rep3/best_stg2.pth"
CLASSES_FILE = REPO / "configs/custom_obb/dota15/classes.txt"
OUT_ROOT = REPO / "out/dota_study/smallobj_infer"

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
SIZE_BINS = [(0.0, 16.0), (16.0, 32.0), (32.0, 96.0), (96.0, 1e9)]
SIZE_BIN_LABELS = ["<16", "16-32", "32-96", ">=96"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def load_classes() -> list[str]:
    return [ln.strip() for ln in CLASSES_FILE.read_text(encoding="utf-8").splitlines()
            if ln.strip()]


def list_patches(limit: int = 0) -> list[Path]:
    files = sorted(p for p in VAL_IMG_DIR.iterdir()
                   if p.is_file() and p.suffix.lower() in IMG_EXTS)
    return files[:limit] if limit else files


def load_deploy_model(device: str = "cuda:0", cfg_path: Path = DEFAULT_CFG,
                      ckpt_path: Path = DEFAULT_CKPT):
    """Load the frozen checkpoint in deploy mode (same path as dota15_task1_infer)."""
    from engine.core import YAMLConfig
    from engine.solver._solver import assert_checkpoint_compat, model_is_obb

    cfg = YAMLConfig(str(cfg_path), resume=None)
    if "HGNetv2" in cfg.yaml_cfg:
        cfg.yaml_cfg["HGNetv2"]["pretrained"] = False
    ckpt = torch.load(str(ckpt_path), map_location="cpu")
    state = ckpt["ema"]["module"] if "ema" in ckpt else ckpt["model"]
    if model_is_obb(cfg.model):
        assert_checkpoint_compat(ckpt)
    cfg.model.load_state_dict(state)
    model = cfg.model.deploy().to(device).eval()
    post = cfg.postprocessor.deploy().to(device).eval()
    size_hw = tuple(int(v) for v in cfg.yaml_cfg["eval_spatial_size"])
    meta = {
        "config": str(cfg_path.relative_to(REPO)),
        "config_sha256": sha256(cfg_path),
        "checkpoint": str(ckpt_path.relative_to(REPO)),
        "checkpoint_sha256": sha256(ckpt_path),
        "weights": "ema.module" if "ema" in ckpt else "model",
        "eval_spatial_size": list(size_hw),
        "num_classes": int(cfg.yaml_cfg.get("num_classes", 16)),
    }
    return model, post, size_hw, meta


def preprocess_pil(im: Image.Image, size_hw) -> torch.Tensor:
    im = im.convert("RGB")
    im = TF.resize(im, list(size_hw))
    return TF.normalize(TF.to_tensor(im), MEAN, STD)


def preprocess_path(path: Path, size_hw):
    with Image.open(path) as im:
        im = im.convert("RGB")
        w, h = im.size
        x = preprocess_pil(im, size_hw)
    return x, (w, h)


def infer_batch(model, post, images: torch.Tensor, orig_sizes: torch.Tensor, device: str):
    """Deploy forward: returns (labels, boxes[N,5] patch px, scores) as numpy."""
    with torch.inference_mode():
        outputs = model(images.to(device))
        labels, boxes, scores = post(outputs, orig_sizes.to(device))
    return labels.cpu().numpy(), boxes.cpu().numpy(), scores.cpu().numpy()


def corners_from_boxes(boxes: np.ndarray) -> np.ndarray:
    """[N,5] (cx,cy,w,h,theta) -> [N,4,2] corners (clockwise)."""
    from engine.deim.obb_geometry import xywhr_to_xyxyxyxy
    t = torch.tensor(np.asarray(boxes, dtype=np.float32).reshape(-1, 5))
    if len(t) == 0:
        return np.zeros((0, 4, 2), dtype=np.float32)
    return xywhr_to_xyxyxyxy(t).numpy().astype(np.float64)


def corners_to_boxes(corners: np.ndarray) -> np.ndarray:
    """[N,4,2] corners -> [N,5] (cx,cy,w,h,theta) via the training converter."""
    from engine.deim.obb_geometry import xyxyxyxy_to_xywhr
    c = torch.tensor(np.asarray(corners, dtype=np.float32).reshape(-1, 4, 2))
    if len(c) == 0:
        return np.zeros((0, 5), dtype=np.float64)
    return xyxyxyxy_to_xywhr(c).numpy().astype(np.float64)


def poly_short_side(corners: np.ndarray) -> float:
    c = np.asarray(corners, dtype=np.float64).reshape(4, 2)
    e1 = float(np.linalg.norm(c[1] - c[0]))
    e2 = float(np.linalg.norm(c[3] - c[0]))
    return min(e1, e2)


def read_patch_gt(stem: str) -> list[dict]:
    """Read patch-level DOTA GT (original quadrilateral, skip difficulty)."""
    path = VAL_PATCH_GT / f"{stem}.txt"
    out = []
    if not path.exists():
        return out
    for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines():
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
        corners = np.asarray(coords, dtype=np.float64).reshape(4, 2)
        out.append({"corners": corners, "cls": parts[8],
                    "short": poly_short_side(corners)})
    return out


def append_jsonl(path: Path, rec: dict) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    recs = []
    with path.open(encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                recs.append(json.loads(ln))
    return recs


def save_json(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=float),
                    encoding="utf-8")


def timer():
    return time.perf_counter()
