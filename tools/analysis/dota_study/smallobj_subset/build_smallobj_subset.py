"""Build a <32px small-object subset from the existing DOTA-v1.5 1024 patches.

Design (frozen before generation):
  - source split: DOTA-v1.5 official train_1024 / val_1024 (no re-splitting,
    no new images, no re-annotation)
  - an IMAGE is kept iff it contains at least one GT with short side < 32 px
  - in a kept image's labelTxt, ONLY boxes with short side < 32 px are written
    (all other boxes are dropped, difficult flag preserved verbatim)
  - images are linked (hardlink preferred, symlink/copy fallback), labels are
    real files; original data is never modified

This yields a compact train/val pair for fast ablation on small objects.
Output layout:
  <out>/train_1024/{images,labelTxt}
  <out>/val_1024/{images,labelTxt}

Usage:
  python build_smallobj_subset.py --src /path/to/DOTA-V1.5/split \
      --out /path/to/DOTA-V1.5/small32 --mode hardlink
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from collections import Counter
from pathlib import Path

import numpy as np

THR = 32.0
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def short_side(c: np.ndarray) -> float:
    return float(min(np.linalg.norm(c[(i + 1) % 4] - c[i]) for i in range(4)))


def link_image(src: Path, dst: Path, mode: str) -> str:
    """Link/copy an image; return the actual mode used."""
    try:
        if mode == "hardlink":
            os.link(src, dst)
            return "hardlink"
    except OSError:
        pass  # cross-device or unsupported -> fallback
    if mode == "symlink":
        dst.symlink_to(src)
        return "symlink"
    shutil.copy2(src, dst)
    return "copy"


def build_split(src_img: Path, src_lb: Path, out_img: Path, out_lb: Path,
                mode: str) -> dict:
    out_img.mkdir(parents=True, exist_ok=True)
    out_lb.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in src_img.iterdir() if p.suffix.lower() in IMG_EXTS)
    n_img = n_keep = n_box_kept = 0
    n_box_total = 0
    cls: Counter = Counter()
    sizes: list[float] = []
    used_mode: Counter = Counter()

    for p in files:
        n_img += 1
        lp = src_lb / (p.stem + ".txt")
        if not lp.exists():
            continue
        kept_lines, have = [], False
        for line in lp.read_text(encoding="utf-8", errors="ignore").splitlines():
            t = line.split()
            if len(t) < 9:
                continue
            try:
                c = np.array([float(v) for v in t[:8]], np.float32).reshape(4, 2)
            except ValueError:
                continue
            n_box_total += 1
            s = short_side(c)
            if s < THR:
                kept_lines.append(line)
                cls[t[8]] += 1
                sizes.append(s)
                n_box_kept += 1
                have = True
        if not have:
            continue
        # image first, then label (only if image link succeeded)
        m = link_image(p, out_img / p.name, mode)
        used_mode[m] += 1
        (out_lb / (p.stem + ".txt")).write_text("\n".join(kept_lines) + "\n",
                                                encoding="utf-8")
        n_keep += 1

    sizes = np.array(sizes)
    return {
        "n_images_scanned": n_img, "n_images_kept": n_keep,
        "n_boxes_scanned": n_box_total, "n_boxes_kept": n_box_kept,
        "kept_short_percentiles": [float(np.percentile(sizes, q)) for q in (5, 25, 50, 75, 95)],
        "n_classes": len(cls), "class_counts": dict(cls.most_common()),
        "link_modes": dict(used_mode),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="DOTA-V1.5/split root")
    ap.add_argument("--out", required=True, help="output root")
    ap.add_argument("--mode", default="hardlink", choices=["hardlink", "symlink", "copy"])
    args = ap.parse_args()

    src, out = Path(args.src), Path(args.out)
    res = {}
    for split in ("train_1024", "val_1024"):
        print(f"building {split} ...", flush=True)
        res[split] = build_split(
            src / split / "images", src / split / "labelTxt",
            out / split / "images", out / split / "labelTxt",
            args.mode)
        d = res[split]
        print(f"  images {d['n_images_kept']}/{d['n_images_scanned']}  "
              f"boxes {d['n_boxes_kept']}/{d['n_boxes_scanned']}  "
              f"modes={d['link_modes']}", flush=True)

    meta = {
        "threshold_px": THR,
        "rule": "keep image iff it has >=1 GT with short side <32px; "
                "labelTxt keeps only such boxes (difficult preserved)",
        "source": str(src),
        "mode": args.mode,
        "splits": res,
    }
    (out / "subset_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", out / "subset_meta.json")


if __name__ == "__main__":
    main()
