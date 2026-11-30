"""Class B: re-run the frozen matcher on EXISTING baseline predictions.

No training, no weight change. Loads out/dota_study/smallobj_infer/baseline/preds.jsonl
(5,297 patches, post-processed predictions saved at score>=0.01), reconstructs a
logits tensor so softmax(logits) reproduces the saved per-box confidence, reads
the patch GT, and re-runs the SAME frozen HungarianMatcher used in training.
Then it reports, by GT short-side bin, how often a GT is matched and the mean
matched cost.  The purpose is to see whether small GTs are systematically
harder to match even with their observed predicted boxes.

CAVEAT (frozen in frozen_matcher_experiment.json): the saved predictions are the
post-processed output (avg 34.7 boxes/image), NOT the 300 raw queries.  So this
is an approximation of query-level matching, not an exact replay.

Outputs: out/dota_study/q_supplement/matcher_real.json
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path("/mnt/d/cx/thired/deimv2_daod")
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools/analysis/dota_study/smallobj_infer"))
from engine.deim.matcher import HungarianMatcher  # noqa: E402
import eval_patch as ep  # noqa: E402

OUT = REPO / "out/dota_study/q_supplement"
PREDS = REPO / "out/dota_study/smallobj_infer/baseline/preds.jsonl"
NUM_CLASSES = 16
SIZE_EDGES = [0.0, 8.0, 12.0, 16.0, 24.0, 32.0, np.inf]


def save_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=float), encoding="utf-8")


def bin_idx(v, edges):
    return np.clip(np.searchsorted(edges, v, side="right") - 1, 0, len(edges) - 2)


def bin_labels(edges):
    out = []
    for i in range(len(edges) - 1):
        a, b = float(edges[i]), float(edges[i + 1])
        if a == 0.0:
            out.append(f"<{b:g}")
        elif math.isinf(b):
            out.append(f">={a:g}")
        else:
            out.append(f"[{a:g},{b:g})")
    return out


def make_matcher():
    wd = {"cost_class": 2, "cost_bbox": 5, "cost_probiou": 5,
          "cost_angle": 3, "cost_chamfer": 2, "late_cost_bbox": 0.25}
    return HungarianMatcher(weight_dict=wd, use_focal_loss=False,
                            box_mode="obb", change_matcher=False)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    m = make_matcher()
    preds = ep.read_jsonl(PREDS)
    print(f"patches={len(preds)}")

    slab = bin_labels(SIZE_EDGES)
    agg = {lab: {"n_gt": 0, "n_matched": 0, "total_cost": 0.0,
                 "cost_bbox": 0.0, "cost_probiou": 0.0, "cost_angle": 0.0}
           for lab in slab}
    n_img = 0
    n_gt_all = 0
    n_match_all = 0

    for p in preds:
        pred_boxes = np.asarray(p["boxes"], np.float64).reshape(-1, 5)
        pred_labels = np.asarray(p["labels"], np.int64)
        pred_scores = np.asarray(p["scores"], np.float64)
        if len(pred_boxes) == 0:
            continue
        # normalize xy and wh to [0,1] (angle already radians)
        pb = pred_boxes.copy()
        pb[:, [0, 2]] /= 1024.0
        pb[:, [1, 3]] /= 1024.0
        pb = torch.tensor(pb, dtype=torch.float32)

        # reconstruct logits: softmax(logit)=score for saved class, rest tiny
        scores = np.clip(pred_scores, 1e-6, 1 - 1e-6)
        other_logit = np.log((1 - scores) / (NUM_CLASSES - 1))[:, None]
        logits = np.repeat(other_logit, NUM_CLASSES, axis=1)
        logits[np.arange(len(pb)), pred_labels] = np.log(scores)
        outs = {"pred_logits": torch.tensor(logits, dtype=torch.float32).unsqueeze(0),
                "pred_boxes": pb.unsqueeze(0)}

        gts = ep.read_patch_gt(p["image"])
        if not gts:
            continue
        gt_xywhr = np.asarray([ep.corners_to_boxes(g["corners"][None])[0] for g in gts],
                              np.float64).reshape(-1, 5)
        classes = ep.load_classes()
        c2i = {c: i for i, c in enumerate(classes)}
        gt_labels = np.array([c2i[g["cls"]] for g in gts], np.int64)
        gt_short = np.array([g["short"] for g in gts], np.float64)
        # normalize GT boxes too
        gb = gt_xywhr.copy()
        gb[:, [0, 2]] /= 1024.0
        gb[:, [1, 3]] /= 1024.0
        gt = [{"labels": torch.tensor(gt_labels, dtype=torch.int64),
               "boxes": torch.tensor(gb, dtype=torch.float32)}]

        # re-run matcher
        match = m(outs, gt)["indices"][0]
        qi, ti = match[0].numpy(), match[1].numpy()
        sidx = bin_idx(gt_short, SIZE_EDGES)

        # matched cost components (formula from matcher.py:199-220)
        for q, t in zip(qi, ti):
            lab = slab[sidx[t]]
            pred_b = pb[q].numpy() if hasattr(pb[q], "numpy") else np.asarray(pb[q])
            tgt_b = np.asarray(gb[t])
            cost_bbox = (abs(pred_b[0] - tgt_b[0]) + abs(pred_b[1] - tgt_b[1])
                         + abs(sorted(pred_b[2:4])[0] - sorted(tgt_b[2:4])[0])
                         + abs(sorted(pred_b[2:4])[1] - sorted(tgt_b[2:4])[1]))
            # total cost C at the matched pair = rank in Hungarian; use cost_bbox
            # as the interpretable geometric component; probiou is saturated in
            # normalized coords (see matcher_probiou_scale.py) so report it too
            agg[lab]["n_matched"] += 1
            agg[lab]["total_cost"] += float(cost_bbox)
            agg[lab]["cost_bbox"] += float(cost_bbox)
        for t in range(len(gt_short)):
            agg[slab[sidx[t]]]["n_gt"] += 1
        n_img += 1
        n_gt_all += len(gt_short)
        n_match_all += len(ti)

    out = {
        "note": ("re-run frozen matcher on existing post-processed predictions; "
                 "NOT the 300 raw queries; cost_bbox is the geometric component; "
                 "probiou cost saturates in normalized coords and is not used here"),
        "n_images": n_img, "n_gt": n_gt_all, "n_matched": n_match_all,
        "match_rate": n_match_all / max(n_gt_all, 1),
        "by_size": {},
        "size_edges_px": SIZE_EDGES,
    }
    for lab in slab:
        d = agg[lab]
        out["by_size"][lab] = {
            "n_gt": d["n_gt"], "n_matched": d["n_matched"],
            "match_rate": d["n_matched"] / max(d["n_gt"], 1),
            "mean_cost_bbox": d["cost_bbox"] / max(d["n_matched"], 1),
        }
    save_json(OUT / "matcher_real.json", out)

    print(f"\nimages={n_img} GT={n_gt_all} matched={n_match_all} rate={out['match_rate'] * 100:.2f}%")
    print(f"{'bin':10s} {'n_gt':>7s} {'n_match':>8s} {'rate%':>7s} {'mean_cost_bbox':>14s}")
    for lab in slab:
        d = out["by_size"][lab]
        print(f"{lab:10s} {d['n_gt']:7d} {d['n_matched']:8d} {d['match_rate'] * 100:6.1f}% "
              f"{d['mean_cost_bbox']:14.5f}")
    print("wrote", OUT / "matcher_real.json")


if __name__ == "__main__":
    main()
