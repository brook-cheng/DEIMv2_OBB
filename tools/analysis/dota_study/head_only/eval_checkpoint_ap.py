"""Evaluate a given checkpoint on patch AP with the Q1 six size bins.

Reuses smallobj_infer's frozen protocol (same as the baseline evaluation):
  - run_baseline-style single-pass inference over full val_1024
  - eval_patch.eval_stratified with the six-bin constant swap (same as q3_ap_by_size.py)

Usage:
  python eval_checkpoint_ap.py --ckpt outputs/dota15_sp_ft_rep3/best_stg2.pth --name baseline
  python eval_checkpoint_ap.py --ckpt outputs/head_only_final/last.pth --name headonly

Outputs: out/dota_study/q_supplement/ap_<name>_sixbins.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from concurrent.futures import ThreadPoolExecutor

import os
_env_repo = os.environ.get("DSH_REPO_ROOT")
REPO = Path(_env_repo) if _env_repo else Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools/analysis/dota_study/smallobj_infer"))
from common import load_deploy_model, preprocess_path, list_patches, infer_batch  # noqa: E402
import eval_patch as ep  # noqa: E402

OUT = REPO / "out/dota_study/q_supplement"
SIZE_BINS = [(0, 8), (8, 12), (12, 16), (16, 24), (24, 32), (32, 1e9)]
LABELS = ["<8", "[8,12)", "[12,16)", "[16,24)", "[24,32)", ">=32"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--config", default="configs/custom_obb/dota15/sp_ft_rep3.yml")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--score-thr", type=float, default=0.01)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--img-dir", default=None, help="override val images dir")
    ap.add_argument("--gt-dir", default=None, help="override val labelTxt dir")
    args = ap.parse_args()

    # Override the frozen common.py constants for remote data layout (no file edits)
    import common as common_mod
    common_mod.REPO = REPO  # fix hardcoded local repo path so relative_to() works
    common_mod.CLASSES_FILE = REPO / "configs/custom_obb/dota15/classes.txt"
    if args.img_dir:
        common_mod.VAL_IMG_DIR = Path(args.img_dir)
    if args.gt_dir:
        common_mod.VAL_PATCH_GT = Path(args.gt_dir)
        ep.VAL_PATCH_GT = Path(args.gt_dir)

    model, post, size_hw, model_meta = load_deploy_model(
        args.device, Path(REPO / args.config), Path(REPO / args.ckpt))
    files = list_patches(args.limit)
    print(f"[{args.name}] {len(files)} patches | ckpt={args.ckpt}", flush=True)

    t0 = time.perf_counter()
    preds = []
    with torch.inference_mode(), ThreadPoolExecutor(args.num_workers) as pool:
        for start in range(0, len(files), args.batch_size):
            chunk = files[start:start + args.batch_size]
            results = list(pool.map(lambda p: preprocess_path(p, size_hw), chunk))
            images = torch.stack([r[0] for r in results])
            orig_sizes = torch.tensor([r[1] for r in results], dtype=torch.float32)
            labels, boxes, scores = infer_batch(model, post, images, orig_sizes, args.device)
            for i, path in enumerate(chunk):
                keep = scores[i] > args.score_thr
                preds.append({"image": path.stem,
                              "labels": labels[i][keep].tolist(),
                              "boxes": boxes[i][keep].tolist(),
                              "scores": scores[i][keep].tolist()})
    infer_s = time.perf_counter() - t0
    print(f"[{args.name}] inference {infer_s:.0f}s, preds={len(preds)}", flush=True)

    # stratified AP with six bins (in-process constant swap, disk script untouched)
    ep.SIZE_BINS = SIZE_BINS
    ep.SIZE_BIN_LABELS = LABELS
    classes = ep.load_classes()
    strat = ep.eval_stratified(preds, classes, args.score_thr)
    overall = ep.eval_overall(preds, classes, args.score_thr,
                              OUT / f"eval_txt_{args.name}")
    res = {"checkpoint": args.ckpt, "name": args.name,
           "n_patches": len(preds), "infer_s": infer_s,
           "overall": overall,
           "by_size": strat,
           "size_bins_px": SIZE_BINS, "labels": LABELS}
    OUT.mkdir(parents=True, exist_ok=True)
    outp = OUT / f"ap_{args.name}_sixbins.json"
    outp.write_text(json.dumps(res, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    print(f"[{args.name}] AP50 overall={overall['AP50']:.4f} "
          f"| " + " ".join(f"{lab}:{strat[lab]['mAP50']:.4f}" for lab in LABELS))
    print("wrote", outp)


if __name__ == "__main__":
    main()
