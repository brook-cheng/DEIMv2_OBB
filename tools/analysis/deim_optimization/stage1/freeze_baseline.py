#!/usr/bin/env python3
"""Task 0: freeze the DEIM-L-1280 geometry/evaluation baseline (read-only).

Writes a baseline manifest under deim_optimization/baseline/: model/config hashes,
code provenance, class mapping, inference parameters, and a hash of the user-provided
jyz/val file list. No model is loaded and no data/config is modified.
"""
from __future__ import annotations
from pathlib import Path as _Path
_PROJ = _Path(__file__).resolve().parents[4]
OUT_ROOT = _PROJ / 'out' / 'deim_optimization' / 'stage1'

import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

ROUND = OUT_ROOT
OUT = ROUND / "baseline"
OUT.mkdir(parents=True, exist_ok=True)


def _p(raw: str) -> Path:
    """Accept Windows paths when this script runs under WSL/Linux."""
    if sys.platform.startswith("win"):
        return Path(raw)
    p = raw.replace("\\", "/")
    if len(p) >= 2 and p[1] == ":":
        return Path("/mnt/" + p[0].lower() + p[2:])
    return Path(p)


DEIM_REPO = _p(r"D:\cx\thired\deimv2_daod")
PROD_REPO = _p(r"D:\cx\projects\01_DigitalSurveryCv2D\code\dl_momvc_v2")
DATA_ROOT = _p(r"D:\project_data\model_test\deimv2_obb_train_data\jyz")
CKPTS = {
    "deim_l_1280": DEIM_REPO / "outputs/test/jyz_l_fz_rep3_1280_last_0925.pth",
    "deim_hp_960": DEIM_REPO / "outputs/test/jyz_hp_fz_rep3_960_best_stg2_1008.pth",
    "yolov11_obb_x": _p(r"D:\cx\projects\01_DigitalSurveryCv2D\code\checkpoints\nw\yolo\3_4_5_jyz_blq_rdq_dlkg_dlsblq.pt"),
}
YMLS = {
    "deim_l_1280_yml": PROD_REPO / "third_party/deimv2_obb/configs/custom_obb/dlzdt/jyz_l_fz_rep3_merge_1280.yml",
    "deim_hp_960_yml": PROD_REPO / "third_party/deimv2_obb/configs/custom_obb/jyz/jyz_hp_fz_rep3_merge_960.yml",
    "deim_l_1280_yml_train_repo": DEIM_REPO / "configs/custom_obb/jyz/l_fz_rep3_merge_1280.yml",
}
CODE = {
    "deim_obb_adapter": PROD_REPO / "project_acceptance/detecter/deim/deim_obb.py",
    "deim_postprocessor": PROD_REPO / "third_party/deimv2_obb/engine/deim/postprocessor.py",
    "deim_obb_geometry": PROD_REPO / "third_party/deimv2_obb/engine/deim/obb_geometry.py",
    "deim_obb_transforms": PROD_REPO / "third_party/deimv2_obb/engine/data/transforms/obb_transforms.py",
    "deim_training_repo_obb_geometry": DEIM_REPO / "engine/deim/obb_geometry.py",
}


def sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_list(paths: list[Path]) -> str:
    h = hashlib.sha256()
    for p in paths:
        h.update(p.name.encode("utf-8"))
        h.update(b"\0")
        h.update(str(p.stat().st_size).encode())
        h.update(b"\n")
    return h.hexdigest()


def git_head(repo: Path) -> dict:
    if not (repo / ".git").exists():
        return {"path": str(repo), "available": False}
    try:
        head = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"],
                                       text=True, stderr=subprocess.DEVNULL).strip()
        branch = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "--abbrev-ref", "HEAD"],
                                         text=True, stderr=subprocess.DEVNULL).strip()
        dirty = bool(subprocess.check_output(["git", "-C", str(repo), "status", "--porcelain"],
                                             text=True, stderr=subprocess.DEVNULL).strip())
        return {"available": True, "head": head, "branch": branch, "dirty": dirty}
    except Exception as e:  # noqa: BLE001
        return {"available": False, "error": str(e)}


def main() -> None:
    manifest = {
        "generated_at_local": __import__("datetime").datetime.now().isoformat(timespec="seconds"),
        "machine": {"platform": platform.platform(), "python": sys.version.split()[0]},
        "deim_repo": str(DEIM_REPO), "prod_repo": str(PROD_REPO),
        "git": {"deim_repo": git_head(DEIM_REPO), "prod_repo": git_head(PROD_REPO)},
        "checkpoints": {k: {"path": str(p), "exists": p.is_file(),
                            "sha256": sha256(p), "size": p.stat().st_size if p.is_file() else None}
                        for k, p in CKPTS.items()},
        "yamls": {k: {"path": str(p), "exists": p.is_file(), "sha256": sha256(p)} for k, p in YMLS.items()},
        "code": {k: {"path": str(p), "exists": p.is_file(), "sha256": sha256(p)} for k, p in CODE.items()},
    }

    # Validation-set file inventory and class mapping (read-only).
    val_imgs = sorted(p for p in (DATA_ROOT / "images/val").rglob("*")
                      if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})
    val_labs = sorted(p for p in (DATA_ROOT / "labels/val").rglob("*.txt"))
    classes_merged = (DATA_ROOT / "classes_merged.txt").read_text(encoding="utf-8", errors="ignore").splitlines()
    classes_merged = [c.strip() for c in classes_merged if c.strip()]
    manifest["val_set"] = {
        "root": str(DATA_ROOT),
        "images": len(val_imgs), "labels": len(val_labs),
        "image_list_sha256": sha256_list(val_imgs),
        "label_list_sha256": sha256_list(val_labs),
        "classes_merged_txt": classes_merged,
        "classes_merged_sha256": sha256(DATA_ROOT / "classes_merged.txt"),
        "note": "user explicitly designated this split as the business validation set",
    }

    # Record exact inference geometry constants as currently coded.
    manifest["inference_geometry_contract"] = {
        "adapter_resize": "torchvision T.Resize((1280,1280)) on PIL RGB ROI crop (non-isotropic stretch)",
        "postprocessor_scale": "cx,w *= orig_w/1280; cy,h *= orig_h/1280; theta preserved",
        "normalization": {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
        "obb_angle_convention": "theta in radians, normalized to [0, pi); long-axis direction",
        "conf_default": 0.25,
    }
    (OUT / "baseline_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                                                encoding="utf-8")

    missing = [k for k, v in manifest["checkpoints"].items() if not v["exists"]]
    missing += [k for k, v in manifest["yamls"].items() if not v["exists"]]
    missing += [k for k, v in manifest["code"].items() if not v["exists"]]
    print(json.dumps({
        "manifest": str(OUT / "baseline_manifest.json"),
        "val_images": len(val_imgs), "val_labels": len(val_labs),
        "classes": len(classes_merged),
        "missing_assets": missing,
        "deim_git": manifest["git"]["deim_repo"],
        "prod_git": manifest["git"]["prod_repo"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
