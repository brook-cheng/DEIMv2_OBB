"""Convert saved patch predictions (jsonl) to DOTA Task1 per-class text files."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from common import corners_from_boxes, load_classes, read_jsonl


def export_task1(preds: list[dict], out_dir: Path, classes: list[str],
                 score_thr: float = 0.05) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    files = {c: (out_dir / f"Task1_{c}.txt").open("w", encoding="utf-8")
             for c in classes}
    counts = {c: 0 for c in classes}
    try:
        for p in preds:
            keep = np.asarray(p["scores"]) > score_thr
            boxes = np.asarray(p["boxes"], np.float64)[keep]
            if len(boxes) == 0:
                continue
            labels = np.asarray(p["labels"], np.int64)[keep]
            scores = np.asarray(p["scores"], np.float64)[keep]
            corners = corners_from_boxes(boxes)
            for lab, score, quad in zip(labels, scores, corners):
                name = classes[int(lab)]
                coords = " ".join(f"{v:.2f}" for v in quad.reshape(-1).tolist())
                files[name].write(f"{p['image']} {score:.6f} {coords}\n")
                counts[name] += 1
    finally:
        for f in files.values():
            f.close()
    return counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--score-thr", type=float, default=0.05)
    args = ap.parse_args()
    preds = read_jsonl(Path(args.preds))
    counts = export_task1(preds, Path(args.out), load_classes(), args.score_thr)
    print(f"Task1 exported: {sum(counts.values())} dets (score>{args.score_thr}) -> {args.out}")
    for k, v in counts.items():
        print(f"  {k:22s} {v}")


if __name__ == "__main__":
    sys.exit(main())
