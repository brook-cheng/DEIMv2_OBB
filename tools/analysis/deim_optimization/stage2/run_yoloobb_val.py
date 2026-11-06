#!/usr/bin/env python3
"""Stage-2 reference: YOLOv11-OBB (11 classes) evaluation on the same jyz/val split.

Ultralytics letterbox preprocessing keeps aspect ratio (no square stretch), so this
runs as a normal OBB val in source-image coordinates. Output is a reference column
for comparing DEIM degradation, not part of the three-view geometry decomposition.
"""
from __future__ import annotations
from pathlib import Path as _Path
_PROJ = _Path(__file__).resolve().parents[4]
OUT_ROOT = _PROJ / 'out' / 'deim_optimization' / 'stage2'

import json
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
DATA = Path("/mnt/d/project_data/model_test/deimv2_obb_train_data/jyz")
CKPT = Path("/mnt/d/cx/projects/01_DigitalSurveryCv2D/code/checkpoints/nw/yolo/3_4_5_jyz_blq_rdq_dlkg_dlsblq.pt")
OUT = OUT_ROOT / "yolo_ref"
OUT.mkdir(parents=True, exist_ok=True)

CLASSES = [c.strip() for c in (DATA / "classes_merged.txt").read_text(encoding="utf-8").splitlines() if c.strip()]


def main():
    yaml_path = OUT / "jyz_val_11c.yaml"
    yaml_path.write_text(yaml.safe_dump({
        "path": str(DATA),
        "train": "images/train",
        "val": "images/val",
        "names": {i: n for i, n in enumerate(CLASSES)},
    }, allow_unicode=True), encoding="utf-8")

    from ultralytics import YOLO
    model = YOLO(str(CKPT))
    results = model.val(data=str(yaml_path), split="val", imgsz=1280, batch=8,
                        conf=0.001, iou=0.7, plots=False, verbose=True, device=0)
    rd = {k: (float(v) if isinstance(v, (int, float)) else v) for k, v in results.results_dict.items()}
    payload = {"ckpt": str(CKPT), "imgsz": 1280, "conf": 0.001,
               "results_dict": rd, "class_names": CLASSES}
    # per-class arrays when available
    try:
        box = results.box
        payload["per_class"] = {
            "ap_class_index": [int(x) for x in box.ap_class_index],
            "p": [float(x) for x in box.p],
            "r": [float(x) for x in box.r],
            "ap50": [float(x) for x in box.ap50],
            "ap": [float(x) for x in box.ap],
        }
    except Exception as e:  # noqa: BLE001
        payload["per_class_error"] = str(e)
    (OUT / "metrics.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(rd, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
