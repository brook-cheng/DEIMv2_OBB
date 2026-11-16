"""Build a 1,500-patch stratified train diagnostic subset for P8/P9."""
from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path("/mnt/disk8t/cx_dir/data/datasets/DOTA-V1.5/split")
IMG = ROOT / "train_1024/images"
GT = ROOT / "train_1024/labelTxt"
OUT = Path("/home/cx/cx_dir/work/dota_study/train_p8_subset")
TARGET = 1500
PER_CLASS = 120


def parse_gt(path):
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
        if diff:
            continue
        c = np.array(coords, np.float32).reshape(4, 2)
        e1 = np.linalg.norm(c[1] - c[0]); e2 = np.linalg.norm(c[3] - c[0])
        out.append((parts[8], float(min(e1, e2))))
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    img_out = OUT / "images"
    img_out.mkdir(parents=True, exist_ok=True)
    for p in img_out.glob("*"):
        p.unlink()

    gt_files = sorted(GT.glob("*.txt"))
    classes = {}
    info = {}
    for f in gt_files:
        items = parse_gt(f)
        cls = sorted({c for c, _ in items})
        info[f.stem] = {"cls": cls, "n_gt": len(items), "n_small": sum(s < 16 for _, s in items)}
        for c in cls:
            classes.setdefault(c, []).append(f.stem)

    rng = random.Random(0)
    selected = []
    seen = set()
    # rare classes first, prefer patches with small objects
    for c in sorted(classes, key=lambda x: len(classes[x])):
        cands = classes[c][:]
        rng.shuffle(cands)
        cands.sort(key=lambda s: info[s]["n_small"], reverse=True)
        n = 0
        for stem in cands:
            if n >= PER_CLASS or len(selected) >= TARGET:
                break
            if stem in seen:
                continue
            selected.append(stem); seen.add(stem); n += 1
    # fill remaining randomly
    rest = [s for s in info if s not in seen]
    rng.shuffle(rest)
    for stem in rest:
        if len(selected) >= TARGET:
            break
        selected.append(stem); seen.add(stem)
    selected = selected[:TARGET]
    for stem in selected:
        src = IMG / f"{stem}.png"
        if not src.exists():
            raise SystemExit(f"missing image {src}")
        (img_out / f"{stem}.png").symlink_to(src)

    gt_rows = [r for s in selected for r in parse_gt(GT / f"{s}.txt")]
    cls_cnt = Counter(c for c, _ in gt_rows)
    short = np.array([s for _, s in gt_rows], dtype=np.float32)
    stats = {
        "target": TARGET,
        "selected_patches": len(selected),
        "n_gt": len(gt_rows),
        "class_counts": dict(sorted(cls_cnt.items())),
        "size_bins": {
            "<16": int((short < 16).sum()),
            "16-32": int(((short >= 16) & (short < 32)).sum()),
            "32-96": int(((short >= 32) & (short < 96)).sum()),
            ">=96": int((short >= 96).sum()),
        },
        "patch_class_counts": dict(Counter(c for s in selected for c in info[s]["cls"])),
    }
    (OUT / "train_subset_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "train_subset_patches.txt").write_text("\n".join(selected), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
