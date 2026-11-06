#!/usr/bin/env python3
"""Stage-2: DEIM-L-1280 inference over the full jyz/val split (2088 images).

Single forward per image, resize to 1280x1280 square, postprocessor called with
orig_size=(1280,1280) so predictions are saved in the NETWORK (1280) coordinate
space. Downstream evaluation maps them to source space as needed.

Writes preds_val.jsonl (resumable) and meta.json. No training, no data changes.
"""
from __future__ import annotations
from pathlib import Path as _Path
_PROJ = _Path(__file__).resolve().parents[4]
OUT_ROOT = _PROJ / 'out' / 'deim_optimization' / 'stage2'

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import torch
from PIL import Image
import torchvision.transforms as T

CKPT = Path("/mnt/d/cx/thired/deimv2_daod/outputs/test/jyz_l_fz_rep3_1280_last_0925.pth")
YML = Path("/mnt/d/cx/projects/01_DigitalSurveryCv2D/code/dl_momvc_v2/third_party/deimv2_obb/configs/custom_obb/dlzdt/jyz_l_fz_rep3_merge_1280.yml")
GEOM_ROOT = Path("/mnt/d/cx/projects/01_DigitalSurveryCv2D/code/dl_momvc_v2/third_party/deimv2_obb")
DATA = Path("/mnt/d/project_data/model_test/deimv2_obb_train_data/jyz")
OUT = OUT_ROOT / "preds"
OUT.mkdir(parents=True, exist_ok=True)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    images = sorted(p for p in (DATA / "images/val").rglob("*")
                    if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})
    if a.limit:
        images = images[: a.limit]
    pred_file = OUT / "preds_val.jsonl"
    seen = set()
    if pred_file.exists():
        with pred_file.open(encoding="utf-8") as f:
            for line in f:
                try:
                    seen.add(json.loads(line)["image"])
                except Exception:
                    continue
        print(f"resume: {len(seen)} already done", flush=True)
    todo = [p for p in images if p.name not in seen]
    print(f"val images total={len(images)}, todo={len(todo)}", flush=True)

    sys.path.insert(0, str(GEOM_ROOT))
    from engine.core.yaml_config import YAMLConfig

    print("loading config/model...", flush=True)
    ycfg = YAMLConfig(str(YML))
    model = ycfg.model.to(a.device)
    post = ycfg.postprocessor
    ckpt = torch.load(str(CKPT), map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"], strict=True)
    del ckpt
    model = model.deploy() if hasattr(model, "deploy") else model.eval()
    post = post.deploy() if hasattr(post, "deploy") else post.eval()
    post = post.to(a.device)
    model.eval()
    print("model ready", flush=True)

    tf = T.Compose([T.Resize((1280, 1280)), T.ToTensor(),
                    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    size_t = torch.tensor([[1280.0, 1280.0]], device=a.device)

    t0 = time.time()
    with pred_file.open("a", encoding="utf-8") as f:
        for i, p in enumerate(todo, 1):
            with Image.open(p) as im:
                im = im.convert("RGB")
                w, h = im.size
                x = tf(im).unsqueeze(0).to(a.device)
            with torch.inference_mode():
                outputs = model(x)
                labels, boxes, scores = post(outputs, size_t)
            labels = labels[0].cpu().numpy().astype(int).tolist()
            boxes = boxes[0].cpu().numpy().astype(float).tolist()
            scores = scores[0].cpu().numpy().astype(float).tolist()
            rec = {"image": p.name, "src_w": w, "src_h": h,
                   "labels": labels, "boxes": boxes, "scores": scores}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if i % 25 == 0:
                f.flush()
                el = time.time() - t0
                rate = el / i
                eta = rate * (len(todo) - i) / 60
                print(f"{i}/{len(todo)}  {rate:.2f}s/img  elapsed={el/60:.1f}min  eta={eta:.1f}min",
                      flush=True)
        f.flush()

    meta = {
        "stage": "2_deim_val_inference",
        "ckpt": str(CKPT), "ckpt_sha256": sha256(CKPT), "yml": str(YML), "yml_sha256": sha256(YML),
        "imgsz": 1280, "input": "square stretch 1280", "output_space": "network 1280 pixels",
        "postprocessor_orig_size": [1280, 1280], "num_top_queries": 300,
        "images_total": len(images), "images_done": len(seen) + len(todo),
        "elapsed_s": round(time.time() - t0, 1),
        "device": a.device,
    }
    (OUT / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("DONE", json.dumps({"done": len(todo), "total": len(images)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
