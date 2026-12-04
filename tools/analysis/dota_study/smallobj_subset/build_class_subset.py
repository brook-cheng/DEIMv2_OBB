"""Build a class-based subset: keep ONLY 6 small-object-heavy classes.

Rule (frozen by user 2026-12-04):
  - qualifying classes (ratio of short-side<32px boxes > 80%):
      small-vehicle, large-vehicle, ship, bridge, helicopter, container-crane
  - an IMAGE is kept iff it contains >=1 box of a qualifying class
  - in a kept image, ALL boxes of qualifying classes are written (all sizes),
    boxes of non-qualifying classes are dropped
  - 16-class label space is unchanged (classes.txt untouched)

Output layout:
  <out>/train_1024/{images,labelTxt}
  <out>/val_1024/{images,labelTxt}

Images are hardlinked (no extra disk, original data untouched).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from collections import Counter
from pathlib import Path

import numpy as np

QUALIFYING = {
    "small-vehicle", "large-vehicle", "ship",
    "bridge", "helicopter", "container-crane",
}
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def link_image(src: Path, dst: Path, mode: str) -> str:
    try:
        if mode == "hardlink":
            os.link(src, dst)
            return "hardlink"
    except OSError:
        pass
    if mode == "symlink":
        dst.symlink_to(src)
        return "symlink"
    shutil.copy2(src, dst)
    return "copy"


def build_split(src_img: Path, src_lb: Path, out_img: Path, out_lb: Path, mode: str) -> dict:
    out_img.mkdir(parents=True, exist_ok=True)
    out_lb.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in src_img.iterdir() if p.suffix.lower() in IMG_EXTS)
    n_img = n_keep = n_box_kept = n_box_lt32_kept = 0
    cls_src: Counter = Counter()
    cls_kept: Counter = Counter()
    used_mode: Counter = Counter()
    for p in files:
        n_img += 1
        lp = src_lb / (p.stem + ".txt")
        if not lp.exists():
            continue
        kept_lines = []
        for line in lp.read_text(encoding="utf-8", errors="ignore").splitlines():
            t = line.split()
            if len(t) < 9:
                continue
            cls_src[t[8]] += 1
            if t[8] not in QUALIFYING:
                continue
            kept_lines.append(line)
            cls_kept[t[8]] += 1
            n_box_kept += 1
            # count small boxes among kept (for sanity only; not a filter)
            try:
                c = np.array([float(v) for v in t[:8]], np.float32).reshape(4, 2)
                s = min(float(np.linalg.norm(c[(i + 1) % 4] - c[i])) for i in range(4))
                if s < 32.0:
                    n_box_lt32_kept += 1
            except ValueError:
                pass
        if not kept_lines:
            continue
        m = link_image(p, out_img / p.name, mode)
        used_mode[m] += 1
        (out_lb / (p.stem + ".txt")).write_text("\n".join(kept_lines) + "\n",
                                                encoding="utf-8")
        n_keep += 1
    return {
        "n_images_scanned": n_img, "n_images_kept": n_keep,
        "n_boxes_scanned": int(sum(cls_src.values())),
        "n_boxes_kept": n_box_kept,
        "n_kept_boxes_lt32": n_box_lt32_kept,
        "n_kept_boxes_ge32": n_box_kept - n_box_lt32_kept,
        "class_counts_kept": dict(cls_kept.most_common()),
        "link_modes": dict(used_mode),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", default="hardlink", choices=["hardlink", "symlink", "copy"])
    args = ap.parse_args()
    src, out = Path(args.src), Path(args.out)
    res = {}
    for split in ("train_1024", "val_1024"):
        print(f"building {split} ...", flush=True)
        res[split] = build_split(src / split / "images", src / split / "labelTxt",
                                 out / split / "images", out / split / "labelTxt", args.mode)
        d = res[split]
        print(f"  images {d['n_images_kept']}/{d['n_images_scanned']}  "
              f"boxes kept {d['n_boxes_kept']} (lt32={d['n_kept_boxes_lt32']}, "
              f"ge32={d['n_kept_boxes_ge32']})  modes={d['link_modes']}", flush=True)
    meta = {
        "rule": "keep image iff >=1 box of a qualifying class; keep ALL boxes of "
                "qualifying classes (all sizes); drop other classes",
        "class_selection": "ratio of short-side<32px boxes > 80% on train split",
        "qualifying_classes": sorted(QUALIFYING),
        "label_space": "16 classes unchanged (classes.txt untouched)",
        "source": str(src), "mode": args.mode, "splits": res,
    }
    (out / "subset_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", out / "subset_meta.json")


if __name__ == "__main__":
    main()
