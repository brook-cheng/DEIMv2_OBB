"""READ-ONLY statistics for class-based small-object subset design.

No dataset is generated, nothing is deleted or modified.

Definitions (frozen by user 2026-12-04):
  - short side = min of the 4 quad edge lengths
  - small-object thresholds: <8, <16, <32 px (cumulative)
  - a class "qualifies" at a threshold if its small-box ratio > 0.80
  - image retained iff it contains >=1 box of a qualifying class;
    in retained images, only qualifying-class boxes are kept (all sizes)

Outputs:
  out/dota_study/q_supplement/class_small_ratio_survey.json

Also estimates training time by scaling the two measured throughputs:
  - full-param bs2 : 80.6 min/epoch on 15,749 images (original DOTA-v1.5 run)
  - head-only bs8 : 14.6 min/epoch on 15,749 images (measured)
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path("/mnt/d/project_data/public/DOTA-V1.5/split")
THRS = [8, 16, 32]
N_IMG_FULL = 15749
MIN_PER_EPOCH_FULL_BS2 = 80.6
MIN_PER_EPOCH_HEAD_BS8 = 14.6


def short_side(c: np.ndarray) -> float:
    return float(min(np.linalg.norm(c[(i + 1) % 4] - c[i]) for i in range(4)))


def scan_split(split: str) -> dict:
    lb = ROOT / split / "labelTxt"
    files = sorted(lb.glob("*.txt"))
    # per class counters
    total: Counter = Counter()
    lt: dict[int, Counter] = {t: Counter() for t in THRS}
    # per image: class -> count, for quick subset sizing
    img_classes: list[dict] = []
    for f in files:
        cimg: Counter = Counter()
        for line in f.read_text(encoding="utf-8", errors="ignore").splitlines():
            t = line.split()
            if len(t) < 9:
                continue
            try:
                c = np.array([float(v) for v in t[:8]], np.float32).reshape(4, 2)
            except ValueError:
                continue
            cls = t[8]
            s = short_side(c)
            total[cls] += 1
            cimg[cls] += 1
            for thr in THRS:
                if s < thr:
                    lt[thr][cls] += 1
        img_classes.append(cimg)

    classes = sorted(total)
    per_class = {}
    for cls in classes:
        n = total[cls]
        per_class[cls] = {
            "n_boxes": n,
            **{f"n_lt{t}": lt[t][cls] for t in THRS},
            **{f"ratio_lt{t}": lt[t][cls] / n for t in THRS},
        }
    return {"n_images": len(files), "n_boxes": int(sum(total.values())),
            "per_class": per_class, "img_classes": img_classes}


def subset_stats(sc: dict, qual: set) -> dict:
    """Images retained and boxes kept (all sizes of qualifying classes)."""
    n_img_keep = 0
    n_box_keep = 0
    for cimg in sc["img_classes"]:
        if any(c in qual for c in cimg):
            n_img_keep += 1
            n_box_keep += sum(v for c, v in cimg.items() if c in qual)
    return {"n_images_retained": n_img_keep, "n_boxes_kept": n_box_keep}


def estimate(n_img: int) -> dict:
    f = n_img / N_IMG_FULL
    return {
        "min_per_epoch_full_bs2": MIN_PER_EPOCH_FULL_BS2 * f,
        "min_per_epoch_head_bs8": MIN_PER_EPOCH_HEAD_BS8 * f,
        "hours_50ep_full_bs2": MIN_PER_EPOCH_FULL_BS2 * f * 50 / 60,
        "hours_10ep_head_bs8": MIN_PER_EPOCH_HEAD_BS8 * f * 10 / 60,
    }


def main():
    splits = {s: scan_split(s) for s in ("train_1024", "val_1024")}
    tr = splits["train_1024"]
    out = {
        "note": "READ-ONLY survey; no dataset generated, nothing deleted",
        "short_side_def": "min of 4 quad edge lengths",
        "qualify_rule": "class ratio_lt{thr} > 0.80 (strict)",
        "splits": {s: {"n_images": splits[s]["n_images"], "n_boxes": splits[s]["n_boxes"]}
                   for s in splits},
        "train_per_class": tr["per_class"],
        "thresholds": {},
    }
    print("=== per-class small-object ratios (train) ===")
    print(f"{'class':22s} {'boxes':>8s} {'<8%':>7s} {'<16%':>7s} {'<32%':>7s}")
    for cls, d in sorted(tr["per_class"].items(), key=lambda kv: -kv[1]["ratio_lt32"]):
        print(f"{cls:22s} {d['n_boxes']:8d} {d['ratio_lt8']*100:6.1f}% "
              f"{d['ratio_lt16']*100:6.1f}% {d['ratio_lt32']*100:6.1f}%")

    for thr in THRS:
        qual = {c for c, d in tr["per_class"].items() if d[f"ratio_lt{thr}"] > 0.80}
        near = {c: round(tr["per_class"][c][f"ratio_lt{thr}"], 3)
                for c in tr["per_class"] if 0.70 < tr["per_class"][c][f"ratio_lt{thr}"] <= 0.80}
        sub = {s: subset_stats(splits[s], qual) for s in splits}
        est = estimate(sub["train_1024"]["n_images_retained"])
        out["thresholds"][f"<{thr}"] = {
            "qualifying_classes": sorted(qual),
            "n_qualifying": len(qual),
            "near_threshold_0.70_0.80": near,
            "subset": sub,
            "train_time_estimate": est,
        }
        print(f"\n=== threshold <{thr}px: {len(qual)} qualifying classes ===")
        print("  classes:", sorted(qual))
        if near:
            print("  near-threshold (0.70-0.80):", near)
        for s in splits:
            d = sub[s]
            print(f"  {s}: images {d['n_images_retained']}/{splits[s]['n_images']}, "
                  f"boxes kept {d['n_boxes_kept']}")
        print(f"  est per epoch: full-bs2 {est['min_per_epoch_full_bs2']:.1f}min, "
              f"head-bs8 {est['min_per_epoch_head_bs8']:.1f}min")
        print(f"  est 50ep full-bs2: {est['hours_50ep_full_bs2']:.1f}h; "
              f"10ep head-bs8: {est['hours_10ep_head_bs8']:.1f}h")

    p = Path("out/dota_study/q_supplement/class_small_ratio_survey.json")
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nwrote", p)


if __name__ == "__main__":
    main()
