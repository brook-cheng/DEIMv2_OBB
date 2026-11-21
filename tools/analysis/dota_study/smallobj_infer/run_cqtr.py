"""CQTR: training-free multi-view trajectory-reliability inference (OBB, DOTA-v1.5).

Protocol frozen BEFORE any val result (see
`docs/engineering/20261121_1055_小目标非训练推理增强实验设计.md` §1):

  * 5 fixed views of every 1024x1024 val_1024 patch:
      V0     full patch, 1024 -> 1024 (1.0x);
      V1-V4  640x640 crops (1.6x zoom) whose centers on the 1024 basis are
             (0.30,0.30), (0.70,0.30), (0.30,0.70), (0.70,0.70); every crop is
             resized to 1024 for inference and its predictions are mapped back
             to patch pixels by adding the crop origin (theta unchanged).
  * per-view predictions: deploy postprocessor, up to 300 queries, score > 0.01,
    box (cx,cy,w,h,theta) in patch pixels.
  * trajectory matching: cross-view, same class, ProbIoU >= 0.3; greedy,
    seed-anchored, descending score; one prediction per view per trajectory.
  * reliability: rel = matched_views / 5.
  * fusion: score-weighted mean of (cx,cy,w,h); theta = weighted circular mean
    with period pi; score = mean(score) * (0.5 + 0.5*rel);
    keep if rel >= 2/5 OR (trajectory is a single V0 prediction and score >= 0.5);
    then class-wise greedy OBB NMS at ProbIoU 0.1.
  * control C1: identical per-view predictions / trajectories / fusion / NMS,
    but score = mean(score) (no reliability factor) -> isolates the effect of
    trajectory-reliability calibration.

No training, no model weight / structure change. Everything is produced from the
same single pass over the per-view predictions (method and control are never
recomputed).

Outputs (`--out`, default `out/dota_study/smallobj_infer/cqtr/`):
  preds.jsonl          method CQTR, same record schema as run_baseline.py
  preds_control.jsonl  control C1, same schema
  meta.json            all frozen parameters, view definitions, matching / NMS
                       rules, timings, counts, bs / device / checkpoint sha
"""
from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from common import (
    OUT_ROOT, append_jsonl, git_commit, infer_batch, list_patches,
    load_deploy_model, preprocess_pil, save_json,
)

# ---------------------------------------------------------------- frozen protocol
PATCH_BASIS = 1024               # val_1024 patches are 1024x1024 (verified)
CROP_SIZE = 640
CROP_CENTERS = ((0.30, 0.30), (0.70, 0.30), (0.30, 0.70), (0.70, 0.70))  # (cx,cy)
N_VIEWS = 5
VIEW_SCORE_THR = 0.01            # per-view predictions kept for matching
MATCH_PROBIOU = 0.3              # cross-view trajectory matching threshold
REL_KEEP = 2.0 / 5.0             # reliability retention threshold
V0_SINGLE_SCORE = 0.5            # score threshold for keeping a V0-only trajectory
RELIABILITY_BASE = 0.5           # score = mean(score) * (base + (1-base)*rel)
NMS_PROBIOU = 0.1                # final class-wise greedy OBB NMS (official merge thr)
SAVED_SCORE_THR = 0.01           # final storage threshold (same as baseline)

PROTOCOL_SOURCE = (
    "docs/engineering/20261121_1055_小目标非训练推理增强实验设计.md §1"
)


# ------------------------------------------------------------------ view handling
def build_view_specs() -> list[dict]:
    """Fixed view set. V0 = full patch; V1-V4 = 640x640 crops on the 1024 basis."""
    specs = [{
        "name": "V0_full",
        "kind": "full",
        "crop_size": None,
        "origin": [0, 0],
        "center_requested": [0.5, 0.5],
        "center_effective": [0.5, 0.5],
        "zoom": 1.0,
        "resize_to": [PATCH_BASIS, PATCH_BASIS],
    }]
    for i, (cx, cy) in enumerate(CROP_CENTERS, start=1):
        x0 = int(round(cx * PATCH_BASIS - CROP_SIZE / 2.0))
        y0 = int(round(cy * PATCH_BASIS - CROP_SIZE / 2.0))
        specs.append({
            "name": f"V{i}_crop_{int(round(cx * 100))}_{int(round(cy * 100))}",
            "kind": "crop",
            "crop_size": CROP_SIZE,
            "origin": [x0, y0],
            "center_requested": [cx, cy],
            "center_effective": [(x0 + CROP_SIZE / 2.0) / PATCH_BASIS,
                                 (y0 + CROP_SIZE / 2.0) / PATCH_BASIS],
            "zoom": PATCH_BASIS / CROP_SIZE,
            "resize_to": [PATCH_BASIS, PATCH_BASIS],
        })
    return specs


def load_and_build_views(path: Path, size_hw, specs: list[dict]):
    """Open one patch once and build every view tensor (patch pixel / crop pixel)."""
    with Image.open(path) as im:
        im = im.convert("RGB")
        src_w, src_h = im.size
        tensors, orig_sizes = [], []
        for sp in specs:
            if sp["kind"] == "full":
                tensors.append(preprocess_pil(im, size_hw))
                # same convention as run_baseline.py: postprocessor scales the
                # normalized boxes by the patch size -> patch pixel coordinates.
                orig_sizes.append((src_w, src_h))
            else:
                cs = sp["crop_size"]
                x0, y0 = sp["origin"]
                # PIL zero-pads the area that falls outside the patch; the fixed
                # 640 windows at centers 0.30/0.70 necessarily cross the border
                # by 12.8 px (documented in meta.engineering_notes).
                crop = im.crop((x0, y0, x0 + cs, y0 + cs))
                tensors.append(preprocess_pil(crop, size_hw))
                orig_sizes.append((cs, cs))
    return tensors, orig_sizes, (src_w, src_h)


def crop_to_patch(boxes: np.ndarray, origin) -> np.ndarray:
    out = np.asarray(boxes, dtype=np.float64).reshape(-1, 5).copy()
    out[:, 0] += origin[0]
    out[:, 1] += origin[1]
    return out


# ------------------------------------------------------------------ geometry ops
def probiou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Pairwise ProbIoU, identical implementation to the evaluator (engine)."""
    from engine.deim.obb_ops import batch_probiou

    a = np.asarray(boxes_a, dtype=np.float32).reshape(-1, 5)
    b = np.asarray(boxes_b, dtype=np.float32).reshape(-1, 5)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float64)
    with torch.inference_mode():
        out = batch_probiou(torch.as_tensor(a), torch.as_tensor(b))
    return out.numpy().astype(np.float64).reshape(len(a), len(b))


def build_trajectories(per_view: list[dict], min_probiou: float = MATCH_PROBIOU):
    """Seed-anchored greedy cross-view matching (same class, ProbIoU >= thr).

    Returns a list of trajectories; a trajectory is a list of (view_idx,
    pred_idx, score) with at most one prediction per view.
    """
    entries = []  # (score, view_idx, pred_idx)
    for v, pv in enumerate(per_view):
        for i, s in enumerate(pv["scores"]):
            entries.append((float(s), v, i))
    entries.sort(key=lambda e: (-e[0], e[1], e[2]))

    used = [np.zeros(len(pv["scores"]), dtype=bool) for pv in per_view]
    iou_cache: dict[tuple[int, int], np.ndarray] = {}

    def get_iou(v: int, w: int) -> np.ndarray:
        key = (v, w)
        if key not in iou_cache:
            iou_cache[key] = probiou_matrix(per_view[v]["boxes"], per_view[w]["boxes"])
        return iou_cache[key]

    trajectories = []
    for score, v, i in entries:
        if used[v][i]:
            continue
        lab = int(per_view[v]["labels"][i])
        members = [(v, i, score)]
        used[v][i] = True
        for w in range(len(per_view)):
            if w == v or used[w].all():
                continue
            cand = (~used[w]) & (per_view[w]["labels"] == lab)
            if not cand.any():
                continue
            iou = get_iou(v, w)[i]
            ok = cand & (iou >= min_probiou)
            if not ok.any():
                continue
            idxs = np.nonzero(ok)[0]
            sc = per_view[w]["scores"][idxs]
            order = np.lexsort((idxs, -sc))
            j = int(idxs[order[0]])
            used[w][j] = True
            members.append((w, j, float(sc[int(order[0])])))
        trajectories.append(members)
    return trajectories


def fuse_trajectory(members, per_view: list[dict]) -> dict:
    """Fuse one trajectory: boxes / theta / scores for both method and control."""
    scores = np.asarray([m[2] for m in members], dtype=np.float64)
    boxes = np.asarray([per_view[v]["boxes"][i] for v, i, _ in members],
                       dtype=np.float64).reshape(-1, 5)
    label = int(per_view[members[0][0]]["labels"][members[0][1]])

    w = scores / scores.sum()
    fused = np.empty(5, dtype=np.float64)
    fused[:4] = (boxes[:, :4] * w[:, None]).sum(axis=0)
    ang = boxes[:, 4]
    c = float((np.cos(2.0 * ang) * w).sum())
    s = float((np.sin(2.0 * ang) * w).sum())
    fused[4] = float((0.5 * np.arctan2(s, c)) % np.pi)

    rel = len({m[0] for m in members}) / float(N_VIEWS)
    mean_score = float(scores.mean())
    score_method = mean_score * (RELIABILITY_BASE + (1.0 - RELIABILITY_BASE) * rel)
    score_control = mean_score
    single_v0 = (len(members) == 1 and members[0][0] == 0)
    keep_method = (rel >= REL_KEEP - 1e-12) or (
        single_v0 and score_method >= V0_SINGLE_SCORE)
    keep_control = (rel >= REL_KEEP - 1e-12) or (
        single_v0 and score_control >= V0_SINGLE_SCORE)
    return {
        "label": label,
        "box": fused,
        "rel": rel,
        "n_views": len(members),
        "score_method": score_method,
        "score_control": score_control,
        "keep_method": bool(keep_method),
        "keep_control": bool(keep_control),
    }


def classwise_obb_nms(boxes: np.ndarray, scores: np.ndarray, labels: np.ndarray,
                      thr: float = NMS_PROBIOU) -> np.ndarray:
    """Deterministic class-wise greedy NMS on ProbIoU (score desc, index tie-break)."""
    n = len(scores)
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    order = np.lexsort((np.arange(n), -np.asarray(scores, dtype=np.float64)))
    iou = probiou_matrix(boxes, boxes)
    keep = []
    for i in order:
        if keep:
            kept = np.asarray(keep, dtype=np.int64)
            same = labels[kept] == labels[i]
            if same.any() and np.any(iou[i, kept[same]] >= thr):
                continue
        keep.append(int(i))
    return np.asarray(keep, dtype=np.int64)


# ------------------------------------------------------------------ main pipeline
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", type=str, default=str(OUT_ROOT / "cqtr"))
    ap.add_argument("--batch-size", type=int, default=4,
                    help="number of 1024x1024 view images per forward (baseline: 4)")
    ap.add_argument("--patches-per-chunk", type=int, default=4,
                    help="patches decoded at once (each contributes 5 views)")
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--score-thr", type=float, default=VIEW_SCORE_THR)
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--debug-per-view", type=str, default="",
                    help="optional jsonl with raw per-view predictions (smoke checks)")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    method_file = out_dir / "preds.jsonl"
    control_file = out_dir / "preds_control.jsonl"
    for f in (method_file, control_file):
        if f.exists():
            f.unlink()
    debug_path = Path(args.debug_per_view) if args.debug_per_view else None
    if debug_path is not None:
        debug_path.parent.mkdir(parents=True, exist_ok=True)
        if debug_path.exists():
            debug_path.unlink()

    files = list_patches(args.limit)
    specs = build_view_specs()
    model, post, size_hw, model_meta = load_deploy_model(args.device)
    params = (sum(p.numel() for p in model.parameters()) if hasattr(model, "parameters")
              else None)
    print(f"CQTR: {len(files)} patches | {N_VIEWS} views/patch | input {size_hw} "
          f"| views per forward={args.batch_size} | score_thr={args.score_thr} "
          f"| device={args.device} | params={params}", flush=True)
    print(f"views: " + " | ".join(
        f'{s["name"]} origin={s["origin"]}' for s in specs), flush=True)

    stats = {
        "patches": 0,
        "per_view_preds": [0] * N_VIEWS,
        "trajectories": 0,
        "rel_hist": {str(k): 0 for k in range(1, N_VIEWS + 1)},
        "kept_method_before_nms": 0,
        "kept_control_before_nms": 0,
        "method_saved": 0,
        "control_saved": 0,
        "method_after_nms": 0,
        "control_after_nms": 0,
        "patches_with_no_views": 0,
        "patches_with_no_trajectory": 0,
    }
    t_pre = t_inf = t_fuse = t_write = 0.0
    t0 = time.perf_counter()

    def flush_note(done: int) -> None:
        elapsed = time.perf_counter() - t0
        rate = done / max(elapsed, 1e-6)
        print(f"[{done}/{len(files)}] {rate:.2f} patch/s ({rate * N_VIEWS:.2f} view/s) "
              f"elapsed={elapsed / 60:.1f}min "
              f"infer={t_inf / 60:.1f}min fuse={t_fuse:.1f}s "
              f"saved={stats['method_saved']}/{stats['control_saved']}", flush=True)

    with ThreadPoolExecutor(args.num_workers) as pool:
        for start in range(0, len(files), args.patches_per_chunk):
            chunk = files[start:start + args.patches_per_chunk]
            ts = time.perf_counter()
            results = list(pool.map(
                lambda p: load_and_build_views(p, size_hw, specs), chunk))
            t_pre += time.perf_counter() - ts

            flat = []       # (patch_idx, view_idx, tensor, orig_size, src)
            for pi, (tensors, orig_sizes, src) in enumerate(results):
                for vi, (t, o) in enumerate(zip(tensors, orig_sizes)):
                    flat.append((pi, vi, t, o, src))
            ts = time.perf_counter()
            per_view_raw = [None] * len(flat)
            for b in range(0, len(flat), args.batch_size):
                batch = flat[b:b + args.batch_size]
                images = torch.stack([item[2] for item in batch])
                orig = torch.tensor([item[3] for item in batch], dtype=torch.float32)
                labels, boxes, scores = infer_batch(model, post, images, orig,
                                                    args.device)
                for j in range(len(batch)):
                    keep = scores[j] > args.score_thr
                    per_view_raw[b + j] = (
                        labels[j][keep].astype(np.int64),
                        boxes[j][keep].astype(np.float64),
                        scores[j][keep].astype(np.float64),
                    )
            t_inf += time.perf_counter() - ts

            ts = time.perf_counter()
            for pi, (tensors, orig_sizes, src) in enumerate(results):
                patch_per_view = []
                for vi, sp in enumerate(specs):
                    idx = pi * N_VIEWS + vi
                    lab, box, sc = per_view_raw[idx]
                    if sp["kind"] == "crop":
                        box = crop_to_patch(box, sp["origin"])
                    patch_per_view.append({"labels": lab, "boxes": box, "scores": sc})
                    stats["per_view_preds"][vi] += int(len(sc))
                    if debug_path is not None:
                        for k in range(len(sc)):
                            append_jsonl(debug_path, {
                                "image": chunk[pi].stem,
                                "view": vi,
                                "view_name": sp["name"],
                                "label": int(lab[k]),
                                "box": box[k].astype(float).tolist(),
                                "score": float(sc[k]),
                            })
                stats["patches"] += 1
                if sum(len(pv["scores"]) for pv in patch_per_view) == 0:
                    stats["patches_with_no_views"] += 1

                trajs = build_trajectories(patch_per_view)
                stats["trajectories"] += len(trajs)
                if not trajs:
                    stats["patches_with_no_trajectory"] += 1

                fused = [fuse_trajectory(m, patch_per_view) for m in trajs]
                for info in fused:
                    stats["rel_hist"][str(info["n_views"])] += 1

                def finalize(scores_key: str, keep_key: str):
                    cand = [f for f in fused if f[keep_key]]
                    if not cand:
                        return (np.zeros(0, np.int64), np.zeros((0, 5), np.float64),
                                np.zeros(0, np.float64))
                    b = np.stack([f["box"] for f in cand])
                    s = np.asarray([f[scores_key] for f in cand], dtype=np.float64)
                    l = np.asarray([f["label"] for f in cand], dtype=np.int64)
                    keep = classwise_obb_nms(b, s, l)
                    keep = keep[s[keep] > SAVED_SCORE_THR]
                    return l[keep], b[keep], s[keep]

                lm, bm, sm = finalize("score_method", "keep_method")
                lc, bc, sc = finalize("score_control", "keep_control")
                stats["kept_method_before_nms"] += sum(
                    1 for f in fused if f["keep_method"])
                stats["kept_control_before_nms"] += sum(
                    1 for f in fused if f["keep_control"])
                stats["method_after_nms"] += len(sm)
                stats["control_after_nms"] += len(sc)
                rec_base = {
                    "image": chunk[pi].stem,
                    "src_w": int(src[0]),
                    "src_h": int(src[1]),
                }
                append_jsonl(method_file, {
                    **rec_base,
                    "labels": [int(v) for v in lm],
                    "boxes": bm.astype(float).tolist(),
                    "scores": sm.astype(float).tolist(),
                })
                append_jsonl(control_file, {
                    **rec_base,
                    "labels": [int(v) for v in lc],
                    "boxes": bc.astype(float).tolist(),
                    "scores": sc.astype(float).tolist(),
                })
                stats["method_saved"] += len(sm)
                stats["control_saved"] += len(sc)
            t_fuse += time.perf_counter() - ts

            done = min(start + args.patches_per_chunk, len(files))
            if done % (args.patches_per_chunk * 20) < args.patches_per_chunk \
                    or done == len(files):
                flush_note(done)

    elapsed = time.perf_counter() - t0
    if torch.cuda.is_available():
        max_mem = int(torch.cuda.max_memory_allocated())
    else:
        max_mem = 0

    meta = {
        "stage": "cqtr_frozen_protocol",
        "method": "CQTR: training-free multi-view trajectory reliability",
        "control": "C1: same per-view predictions/trajectories/fusion/NMS, "
                   "score = mean(score) (reliability factor disabled)",
        "protocol_source": PROTOCOL_SOURCE,
        "model": model_meta,
        "checkpoint_sha256": model_meta["checkpoint_sha256"],
        "config_sha256": model_meta["config_sha256"],
        "git_commit": git_commit(),
        "images": len(files),
        "input": "stretch resize to eval_spatial_size (1024); ImageNet normalize; "
                 "deploy postprocessor (300 queries)",
        "output_space": "patch pixel coordinates (cx,cy,w,h,theta), theta in [0,pi)",
        "score_thresholds": {
            "per_view_kept_for_matching": args.score_thr,
            "final_saved": SAVED_SCORE_THR,
            "note": "evaluation re-thresholds internally, same as baseline",
        },
        "view_set": {
            "n_views": N_VIEWS,
            "definition": "V0 = full 1024->1024; V1-V4 = 640x640 crops centered "
                          "at (0.30,0.30),(0.70,0.30),(0.30,0.70),(0.70,0.70) on the "
                          "1024 basis, each resized to 1024 for inference",
            "views": specs,
            "patch_mapping": "crop predictions are in crop pixels (postprocessor "
                             "orig size 640) and are mapped back by adding the crop "
                             "origin; theta and w/h are unchanged",
        },
        "trajectory_matching": {
            "class_aware": True,
            "metric": "ProbIoU (engine.deim.obb_ops.batch_probiou; same as evaluator)",
            "min_probiou": MATCH_PROBIOU,
            "assignment": "seed-anchored greedy: all per-view predictions sorted by "
                          "descending score (ties: view_idx, pred_idx); the seed starts "
                          "a trajectory and each other view (in fixed V0..V4 order) "
                          "contributes the highest-score unused same-class prediction "
                          "with ProbIoU(seed, candidate) >= 0.3; at most one prediction "
                          "per view per trajectory",
            "reliability": "rel = matched_views / 5 (the seed's view included)",
        },
        "fusion": {
            "center_wh": "score-weighted mean over trajectory members for cx,cy,w,h",
            "theta": "score-weighted circular mean of 2*theta on the unit circle, "
                     "back to [0,pi) with period pi",
            "method_score": "mean(score) * (0.5 + 0.5*rel)",
            "control_score": "mean(score)",
            "retention": "rel >= 2/5 OR (single-view trajectory from V0 and score "
                         ">= 0.5); applied identically to method and control with "
                         "their own scores",
            "nms": "class-wise greedy OBB NMS at ProbIoU >= 0.1 (official merge "
                   "threshold), descending score, deterministic tie-break",
        },
        "frozen_parameters": {
            "patch_basis": PATCH_BASIS,
            "crop_size": CROP_SIZE,
            "crop_centers_xy": [list(c) for c in CROP_CENTERS],
            "n_views": N_VIEWS,
            "match_probiou": MATCH_PROBIOU,
            "rel_denominator": N_VIEWS,
            "rel_keep": REL_KEEP,
            "v0_single_score": V0_SINGLE_SCORE,
            "reliability_base": RELIABILITY_BASE,
            "nms_probiou": NMS_PROBIOU,
            "per_view_score_thr": args.score_thr,
            "saved_score_thr": SAVED_SCORE_THR,
            "no_val_tuning": True,
            "exploratory": False,
        },
        "engineering_notes": [
            "640x640 windows centered at 0.30/0.70 on a 1024 basis necessarily "
            "extend 12.8 px beyond the patch on the outer sides; the window is kept "
            "at the specified (integer-rounded) center and the out-of-patch area is "
            "zero-padded by PIL.crop (same convention as DOTA tile padding). Effective "
            "centers after integer rounding are within 0.2 px of the requested ones "
            "(see view_set.views[*].center_effective).",
            "V0 postprocessor orig size is the patch's own size (1024x1024), identical "
            "to run_baseline.py, so V0 predictions are directly comparable to baseline.",
            "method and control are produced from the same single pass over the "
            "per-view predictions; no per-view inference is repeated.",
            "all parameters were frozen before running on val; no parameter was "
            "adjusted after seeing val results.",
        ],
        "runtime": {
            "batch_size_views_per_forward": args.batch_size,
            "patches_per_forward": 1,
            "views_per_patch": N_VIEWS,
            "patches_per_decode_chunk": args.patches_per_chunk,
            "num_workers": args.num_workers,
            "device": args.device,
            "elapsed_s": round(elapsed, 1),
            "decode_preprocess_s": round(t_pre, 1),
            "inference_s": round(t_inf, 1),
            "matching_fusion_s": round(t_fuse, 1),
            "sec_per_patch": round(elapsed / max(len(files), 1), 4),
            "views_per_sec": round(len(files) * N_VIEWS / max(elapsed, 1e-6), 2),
            "gpu_max_memory_allocated_bytes": max_mem,
        },
        "counts": {
            "patches": stats["patches"],
            "per_view_predictions": stats["per_view_preds"],
            "per_view_predictions_total": int(sum(stats["per_view_preds"])),
            "trajectories": stats["trajectories"],
            "trajectories_by_matched_views": stats["rel_hist"],
            "patches_with_no_per_view_predictions": stats["patches_with_no_views"],
            "patches_with_no_trajectory": stats["patches_with_no_trajectory"],
            "kept_before_nms": {
                "method": stats["kept_method_before_nms"],
                "control": stats["kept_control_before_nms"],
            },
            "after_nms": {
                "method": stats["method_after_nms"],
                "control": stats["control_after_nms"],
            },
            "saved": {
                "method": stats["method_saved"],
                "control": stats["control_saved"],
            },
        },
        "no_training": True,
        "no_weight_change": True,
        "no_structure_change": True,
        "outputs": {
            "method": str(method_file),
            "control": str(control_file),
        },
    }
    save_json(meta, out_dir / "meta.json")
    print(f"DONE CQTR: {stats['patches']} patches | "
          f"per-view preds {sum(stats['per_view_preds'])} | "
          f"trajectories {stats['trajectories']} | "
          f"saved method={stats['method_saved']} control={stats['control_saved']} | "
          f"{elapsed / 60:.1f} min | infer {t_inf / 60:.1f} min | -> {out_dir}",
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
