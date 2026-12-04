"""Survey DOTA-v1.5 split for a <32px small-object subset (read-only).

For each split (train_1024 / val_1024):
  - total images / boxes
  - boxes with short side < 32 px
  - images containing at least one such box
  - category and size distributions after filtering

Short side = min of the 4 quad edge lengths (same as collect_attn.py:80-88).
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path("/mnt/d/project_data/public/DOTA-V1.5/split")
THR = 32.0
BINS = [0, 8, 12, 16, 24, 32, np.inf]


def short_side(c: np.ndarray) -> float:
    return float(min(np.linalg.norm(c[(i + 1) % 4] - c[i]) for i in range(4)))


def scan(split: str) -> dict:
    lb = ROOT / split / "labelTxt"
    files = sorted(lb.glob("*.txt"))
    n_img = len(files)
    n_box = 0
    n_small = 0
    imgs_with_small = 0
    cls_all: Counter = Counter()
    cls_small: Counter = Counter()
    smalls: list[float] = []
    for f in files:
        have = False
        for line in f.read_text(encoding="utf-8", errors="ignore").splitlines():
            t = line.split()
            if len(t) < 9:
                continue
            try:
                c = np.array([float(v) for v in t[:8]], np.float32).reshape(4, 2)
            except ValueError:
                continue
            n_box += 1
            cls_all[t[8]] += 1
            s = short_side(c)
            if s < THR:
                n_small += 1
                cls_small[t[8]] += 1
                smalls.append(s)
                have = True
        if have:
            imgs_with_small += 1
    smalls = np.array(smalls)
    hist = [int(((smalls >= a) & (smalls < b)).sum()) for a, b in zip(BINS, BINS[1:])]
    return {
        "split": split, "n_images": n_img, "n_boxes": n_box,
        "n_boxes_lt32": n_small, "frac_boxes_lt32": n_small / max(n_box, 1),
        "n_images_with_lt32": imgs_with_small,
        "frac_images_with_lt32": imgs_with_small / max(n_img, 1),
        "small_short_percentiles": [float(np.percentile(smalls, q)) for q in (5, 25, 50, 75, 95)],
        "small_size_hist": dict(zip([f"{a:g}-{b:g}" for a, b in zip(BINS, BINS[1:])], hist)),
        "n_classes_all": len(cls_all), "n_classes_small": len(cls_small),
        "cls_small": dict(cls_small.most_common()),
    }


def main():
    out = {s: scan(s) for s in ("train_1024", "val_1024")}
    Path("out/dota_study/q_supplement/smallobj_subset_survey.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    for s, d in out.items():
        print(f"=== {s} ===")
        print(f"  images {d['n_images']}, boxes {d['n_boxes']}")
        print(f"  boxes <32px: {d['n_boxes_lt32']} ({d['frac_boxes_lt32']*100:.1f}%)")
        print(f"  images with >=1 <32px box: {d['n_images_with_lt32']} "
              f"({d['frac_images_with_lt32']*100:.1f}%)")
        print(f"  small short-side percentiles [5,25,50,75,95]: {np.round(d['small_short_percentiles'],1)}")
        print(f"  small size hist: {d['small_size_hist']}")
        print(f"  classes: all={d['n_classes_all']} small={d['n_classes_small']}")
        print(f"  top small classes: {list(d['cls_small'].items())[:6]}")


if __name__ == "__main__":
    main()
