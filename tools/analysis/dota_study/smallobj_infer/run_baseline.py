"""P0 baseline: single-pass standard inference over the full DOTA-v1.5 val_1024 split.

Protocol: stretch-resize patch to eval_spatial_size (1024), ImageNet normalization,
deploy postprocessor, up to 300 queries per patch, boxes in patch pixel coords
(cx,cy,w,h,theta). Predictions below --score-thr are dropped only for storage;
evaluation re-thresholds at 0.01 for patch AP and 0.05 for the official Task1 path.

No training, no model weight/structure change, no re-collection of features.
"""
from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from common import (
    OUT_ROOT, append_jsonl, git_commit, infer_batch, list_patches,
    load_deploy_model, preprocess_path, save_json,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", type=str, default=str(OUT_ROOT / "baseline"))
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--score-thr", type=float, default=0.01)
    ap.add_argument("--device", type=str, default="cuda:0")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_file = out_dir / "preds.jsonl"
    if pred_file.exists():
        pred_file.unlink()

    files = list_patches(args.limit)
    model, post, size_hw, model_meta = load_deploy_model(args.device)
    print(f"baseline: {len(files)} patches | input {size_hw} | bs={args.batch_size} "
          f"| score_thr={args.score_thr} | device={args.device}", flush=True)

    t0 = time.perf_counter()
    n_det = 0
    with torch.inference_mode(), ThreadPoolExecutor(args.num_workers) as pool:
        for start in range(0, len(files), args.batch_size):
            chunk = files[start:start + args.batch_size]
            results = list(pool.map(lambda p: preprocess_path(p, size_hw), chunk))
            images = torch.stack([r[0] for r in results])
            orig_sizes = torch.tensor([r[1] for r in results], dtype=torch.float32)
            labels, boxes, scores = infer_batch(model, post, images, orig_sizes, args.device)
            for i, path in enumerate(chunk):
                keep = scores[i] > args.score_thr
                rec = {
                    "image": path.stem,
                    "src_w": int(orig_sizes[i, 0].item()),
                    "src_h": int(orig_sizes[i, 1].item()),
                    "labels": [int(v) for v in labels[i][keep]],
                    "boxes": boxes[i][keep].astype(float).tolist(),
                    "scores": scores[i][keep].astype(float).tolist(),
                }
                append_jsonl(pred_file, rec)
                n_det += int(keep.sum())
            done = min(start + args.batch_size, len(files))
            if done % (args.batch_size * 20) < args.batch_size or done == len(files):
                rate = done / max(time.perf_counter() - t0, 1e-6)
                print(f"[{done}/{len(files)}] {rate:.2f} img/s "
                      f"elapsed={(time.perf_counter()-t0)/60:.1f}min", flush=True)

    elapsed = time.perf_counter() - t0
    meta = {
        "stage": "p0_baseline_single_pass",
        "method": "baseline",
        "model": model_meta,
        "checkpoint_sha256": model_meta["checkpoint_sha256"],
        "git_commit": git_commit(),
        "images": len(files),
        "predictions_saved": n_det,
        "score_thr_saved": args.score_thr,
        "batch_size": args.batch_size,
        "input": "stretch resize to eval_spatial_size; ImageNet normalize; deploy postprocessor",
        "output_space": "patch pixel coordinates (cx,cy,w,h,theta)",
        "elapsed_s": round(elapsed, 1),
        "sec_per_image": round(elapsed / max(len(files), 1), 4),
        "device": args.device,
        "no_training": True,
        "no_weight_change": True,
        "note": "predictions saved for patch-level AP (conf>0.01) and official Task1 export (conf>0.05)",
    }
    save_json(meta, out_dir / "meta.json")
    print(f"DONE baseline: {len(files)} images, {n_det} saved predictions, "
          f"{elapsed/60:.1f} min -> {out_dir}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
