"""Patch-level evaluation for small-object inference experiments.

Two evaluations:
1. Overall patch-level AP (mAP50-95 / AP50 / AP75), using engine.eval.dota_eval
   (ProbIoU matching, COCO-style 101-point AP) on per-image text files;
2. Size-stratified AP by GT short side (<16 / 16-32 / 32-96 / >=96 px), COCO-like:
   GT outside the size range are ignored, and predictions matched (same class,
   ProbIoU>=0.5) to those ignored GT are removed from the precision/recall curve.
   This keeps the size-stratified numbers comparable between methods.

No training / inference here; only evaluation of saved predictions.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

from common import (
    OUT_ROOT, SIZE_BIN_LABELS, SIZE_BINS, VAL_PATCH_GT, corners_from_boxes,
    corners_to_boxes, load_classes, read_jsonl, read_patch_gt, save_json,
)

IOUV = np.linspace(0.5, 0.95, 10)


def _probiou_matrix(gt_boxes_xywhr: np.ndarray, pred_boxes_xywhr: np.ndarray) -> np.ndarray:
    from engine.deim.obb_ops import batch_probiou
    if len(gt_boxes_xywhr) == 0 or len(pred_boxes_xywhr) == 0:
        return np.zeros((len(gt_boxes_xywhr), len(pred_boxes_xywhr)), dtype=np.float64)
    gt = torch.tensor(gt_boxes_xywhr, dtype=torch.float32)
    pd = torch.tensor(pred_boxes_xywhr, dtype=torch.float32)
    out = batch_probiou(gt, pd).squeeze(-1).numpy().astype(np.float64)
    return out.reshape(len(gt_boxes_xywhr), len(pred_boxes_xywhr))


def write_overall_det_files(preds: list[dict], det_dir: Path, classes: list[str],
                            conf_thresh: float) -> None:
    det_dir.mkdir(parents=True, exist_ok=True)
    for p in preds:
        path = det_dir / f"{p['image']}.txt"
        lines = []
        for lab, box, score in zip(p["labels"], p["boxes"], p["scores"]):
            if score < conf_thresh:
                continue
            corners = corners_from_boxes(np.asarray([box], np.float64))[0]
            coords = " ".join(f"{v:.2f}" for v in corners.reshape(-1).tolist())
            lines.append(f"{coords} {classes[int(lab)]} {score:.6f}")
        path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def eval_overall(preds: list[dict], classes: list[str], conf_thresh: float,
                 det_dir: Path) -> dict:
    from engine.eval.dota_eval import evaluate_dota
    write_overall_det_files(preds, det_dir, classes, conf_thresh)
    image_list = sorted(p["image"] for p in preds)
    return evaluate_dota(str(det_dir), str(VAL_PATCH_GT), classes,
                         image_list=image_list, conf_thresh=conf_thresh)


def eval_stratified(preds: list[dict], classes: list[str], conf_thresh: float) -> dict:
    from engine.eval.obb_eval import ap_per_class, match_predictions

    cls2id = {c: i for i, c in enumerate(classes)}
    acc = {lab: {"tp": [], "conf": [], "pred_cls": [], "target_cls": [],
                 "n_gt": 0, "n_pred": 0, "n_ignored": 0}
           for lab in SIZE_BIN_LABELS}
    for p in preds:
        gts = read_patch_gt(p["image"])
        gt_boxes = np.asarray([g["corners"] for g in gts], np.float64).reshape(-1, 4, 2) \
            if gts else np.zeros((0, 4, 2), np.float64)
        gt_cls = np.array([cls2id[g["cls"]] for g in gts], np.int64)
        gt_short = np.array([g["short"] for g in gts], np.float64)
        gt_xywhr = np.asarray(
            [corners_to_boxes(g["corners"][None])[0] for g in gts],
            np.float64).reshape(-1, 5) if gts else np.zeros((0, 5), np.float64)

        keep = np.asarray(p["scores"]) >= conf_thresh
        pred_boxes = np.asarray(p["boxes"], np.float64)[keep]
        pred_scores = np.asarray(p["scores"], np.float64)[keep]
        pred_cls = np.asarray(p["labels"], np.int64)[keep]
        pred_xywhr = pred_boxes.reshape(-1, 5) if len(pred_boxes) else np.zeros((0, 5))
        iou = _probiou_matrix(gt_xywhr, pred_xywhr)      # [M_gt, N_pred]

        for lo, hi, lab in zip([b[0] for b in SIZE_BINS], [b[1] for b in SIZE_BINS],
                               SIZE_BIN_LABELS):
            a = acc[lab]
            in_m = (gt_short >= lo) & (gt_short < hi)
            out_m = ~in_m
            n_in = int(in_m.sum())
            a["n_gt"] += n_in
            a["n_pred"] += int(len(pred_scores))
            if n_in == 0:
                continue
            if len(pred_scores) == 0:
                a["tp"].append(np.zeros((0, len(IOUV)), bool))
                a["conf"].append(np.zeros(0))
                a["pred_cls"].append(np.zeros(0, np.int64))
                a["target_cls"].append(gt_cls[in_m])
                continue
            iou_in = iou[in_m]
            correct = match_predictions(pred_cls, gt_cls[in_m], iou_in, IOUV)
            # COCO-like ignore: prediction matched to out-of-range GT (same class, >=0.5)
            ignore = np.zeros(len(pred_scores), bool)
            if out_m.any():
                iou_out = iou[out_m]
                best_out = np.zeros(len(pred_scores))
                for gi, gcls in enumerate(gt_cls[out_m]):
                    sel = pred_cls == gcls
                    if sel.any():
                        best_out[sel] = np.maximum(best_out[sel], iou_out[gi][sel])
                ignore = best_out >= 0.5
            a["n_ignored"] += int(ignore.sum())
            a["tp"].append(correct[~ignore])
            a["conf"].append(pred_scores[~ignore])
            a["pred_cls"].append(pred_cls[~ignore])
            a["target_cls"].append(gt_cls[in_m])

    out = {}
    for lab in SIZE_BIN_LABELS:
        a = acc[lab]
        if a["n_gt"] == 0:
            out[lab] = {"n_gt": 0, "n_pred": 0, "skipped": True}
            continue
        tp = np.concatenate(a["tp"], 0) if a["tp"] else np.zeros((0, len(IOUV)), bool)
        conf = np.concatenate(a["conf"]) if a["conf"] else np.zeros(0)
        pred_cls = np.concatenate(a["pred_cls"]) if a["pred_cls"] else np.zeros(0, np.int64)
        target_cls = np.concatenate(a["target_cls"]) if a["target_cls"] else np.zeros(0, np.int64)
        if len(conf) == 0 or len(target_cls) == 0:
            out[lab] = {"n_gt": a["n_gt"], "n_pred": int(a["n_pred"]),
                        "n_ignored": a["n_ignored"], "mAP50": 0.0,
                        "mAP75": 0.0, "mAP50_95": 0.0, "n_classes": 0}
            continue
        stats = ap_per_class(tp, conf, pred_cls, target_cls)
        out[lab] = {
            "n_gt": int(a["n_gt"]),
            "n_pred": int(a["n_pred"]),
            "n_ignored": int(a["n_ignored"]),
            "n_classes": int(len(stats["unique_classes"])),
            "mAP50": float(np.mean(stats["ap50"])) if len(stats["ap50"]) else 0.0,
            "mAP75": float(np.mean(stats["ap75"])) if len(stats["ap75"]) else 0.0,
            "mAP50_95": float(np.mean(stats["map50_95"])) if len(stats["map50_95"]) else 0.0,
            "per_class_mAP50": {
                classes[int(c)]: float(stats["ap50"][i])
                for i, c in enumerate(stats["unique_classes"])},
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True, help="jsonl with image/labels/boxes/scores")
    ap.add_argument("--name", required=True, help="short name for output json")
    ap.add_argument("--out-dir", default=str(OUT_ROOT))
    ap.add_argument("--conf-thresh", type=float, default=0.01)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    classes = load_classes()
    preds = read_jsonl(Path(args.preds))
    out_dir = Path(args.out_dir)
    print(f"eval {args.name}: {len(preds)} patches, conf>={args.conf_thresh}", flush=True)

    overall = eval_overall(preds, classes, args.conf_thresh,
                           out_dir / f"eval_txt_{args.name}")
    print(f"overall: AP50={overall['AP50']:.4f} AP75={overall['AP75']:.4f} "
          f"mAP50-95={overall['mAP50_95']:.4f} P={overall['precision']:.4f} "
          f"R={overall['recall']:.4f}", flush=True)

    stratified = eval_stratified(preds, classes, args.conf_thresh)
    for lab, r in stratified.items():
        if r.get("skipped"):
            print(f"  {lab}: no GT")
            continue
        print(f"  {lab:8s} n_gt={r['n_gt']:6d} n_pred={r['n_pred']:7d} "
              f"ignored={r['n_ignored']:6d} AP50={r['mAP50']:.4f} "
              f"AP75={r['mAP75']:.4f} mAP50-95={r['mAP50_95']:.4f}", flush=True)

    payload = {
        "method": args.name,
        "preds_file": str(args.preds),
        "n_patches": len(preds),
        "conf_thresh": args.conf_thresh,
        "iou_thresholds": IOUV.tolist(),
        "overall": overall,
        "stratified_by_gt_short_side": stratified,
        "size_bins_px": [list(b) for b in SIZE_BINS],
        "size_bin_labels": SIZE_BIN_LABELS,
        "note": "patch-level AP; ProbIoU matching; stratified AP uses GT-short-side bins "
                "with COCO-like ignore of predictions matched to out-of-range GT (>=0.5, same class)",
    }
    save_json(payload, out_dir / f"eval_{args.name}.json")
    print(f"wrote {out_dir / f'eval_{args.name}.json'}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
