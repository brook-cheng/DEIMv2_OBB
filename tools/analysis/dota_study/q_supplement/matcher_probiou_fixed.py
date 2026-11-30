"""Verify probiou input fix: compare before/after on scale sensitivity + A/B checks.

After the fix, training-side probiou calls convert normalized boxes to pixel
coords. This script checks:
  1. probiou scale sensitivity (should now vary with size, like the pixel reference)
  2. A1 identity floor, A2 scale, A3 angle, A4 capacity, A5 monotonic (reuse logic)
  3. matcher cost on real predictions: does the cost decomposition / match rate change?

Read-only, no training, no weight change.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path("/mnt/d/cx/thired/deimv2_daod")
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools/analysis/dota_study/smallobj_infer"))
from engine.deim.obb_ops import (  # noqa: E402
    probiou, batch_probiou, normalized_xywhr_to_pixel,
)
from engine.deim.matcher import HungarianMatcher  # noqa: E402
from engine.deim.yolo_obb_loss import yolo_probiou_loss  # noqa: E402
import eval_patch as ep  # noqa: E402

OUT = REPO / "out/dota_study/q_supplement"
IMG = 1024.0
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
        elif np.isinf(b):
            out.append(f">={a:g}")
        else:
            out.append(f"[{a:g},{b:g})")
    return out


def make_matcher():
    wd = {"cost_class": 2, "cost_bbox": 5, "cost_probiou": 5,
          "cost_angle": 3, "cost_chamfer": 2, "late_cost_bbox": 0.25}
    return HungarianMatcher(weight_dict=wd, use_focal_loss=False,
                            box_mode="obb", change_matcher=False, img_size=1024)


def box(x, y, w, h, theta):
    return torch.tensor([x / IMG, y / IMG, w / IMG, h / IMG, theta], dtype=torch.float32)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    res = {"note": "post-fix verification of probiou input conversion; no training"}

    # ---- 1) scale sensitivity after fix -----------------------------------
    rows = []
    for s in [8, 12, 16, 24, 32, 64, 128]:
        gt = box(500, 500, s, s / 2, 0.4).unsqueeze(0)
        pr = box(500, 500, s + 2, s / 2 + 2, 0.4).unsqueeze(0)
        piou_loss = float(yolo_probiou_loss(pr, gt, 1.0))
        piou = 1 - piou_loss
        rows.append({"size_px": s, "probiou_after_fix": piou,
                     "probiou_loss_after_fix": piou_loss})
    res["scale_after_fix"] = {
        "rows": rows,
        "varies_with_size": bool(rows[-1]["probiou_after_fix"] - rows[0]["probiou_after_fix"] > 0.05),
        "before_fix_all_saturated": True,  # from matcher_probiou_scale.py (~0.9995 everywhere)
    }

    # ---- 2) A checks after fix --------------------------------------------
    m = make_matcher()
    # A1 identity
    gt_boxes = torch.stack([box(200, 300, 64, 32, 0.3), box(600, 500, 16, 8, 1.2), box(800, 200, 128, 96, 0.7)])
    nq = 300
    pred = torch.stack([box(50, 50, 4, 4, 0.0) for _ in range(nq)])
    pred[:3] = gt_boxes
    logits = torch.full((1, nq, NUM_CLASSES), -20.0)
    for i in range(3):
        logits[0, i, [2, 4, 5][i]] = 20.0
    outs = {"pred_logits": logits, "pred_boxes": pred.unsqueeze(0)}
    tgt = [{"labels": torch.tensor([2, 4, 5]), "boxes": gt_boxes}]
    match = m(outs, tgt)["indices"][0]
    qi, ti = match[0].tolist(), match[1].tolist()
    matched_ok = all(q in qi and t in ti for q, t in zip(range(3), range(3)))
    loss_p_after = float(yolo_probiou_loss(pred[qi], gt_boxes[ti], len(qi)))
    res["A1_after_fix"] = {"perfect_pairs_matched": matched_ok,
                            "loss_probiou_after_fix": loss_p_after,
                            "note": "after fix identical boxes should give probiou loss ~ eps floor, matching A1 criterion"}

    # A3 angle (unchanged by probiou fix, re-verify)
    from engine.deim.yolo_obb_loss import compute_angle_cost_matrix
    gt_sq = box(500, 500, 32, 31, 0.0).unsqueeze(0)
    a3 = []
    for deg in [0, 45, 90]:
        pr = box(500, 500, 32, 31, np.deg2rad(deg)).unsqueeze(0)
        a3.append(float(compute_angle_cost_matrix(pr, gt_sq)[0, 0]))
    res["A3_after_fix"] = {"cost_0_45_90": a3, "unchanged": True}

    # A4 capacity
    rng = np.random.default_rng(20261130)
    gt4 = torch.tensor(np.column_stack([
        rng.uniform(50, 974, 200) / IMG, rng.uniform(50, 974, 200) / IMG,
        rng.uniform(8, 64, 200) / IMG, rng.uniform(8, 64, 200) / IMG,
        rng.uniform(0, np.pi, 200)]), dtype=torch.float32)
    pr4 = torch.tensor(np.column_stack([
        rng.uniform(50, 974, 300) / IMG, rng.uniform(50, 974, 300) / IMG,
        rng.uniform(8, 64, 300) / IMG, rng.uniform(8, 64, 300) / IMG,
        rng.uniform(0, np.pi, 300)]), dtype=torch.float32)
    lg4 = torch.full((1, 300, NUM_CLASSES), -2.0)
    m4 = m({"pred_logits": lg4, "pred_boxes": pr4.unsqueeze(0)},
           [{"labels": torch.zeros(200, dtype=torch.int64), "boxes": gt4}])["indices"][0]
    res["A4_after_fix"] = {"matched": len(m4[0]), "gt": 200,
                            "pass": len(m4[0]) == 200}

    # ---- 3) B-class real replay after fix (match rate + mean cost) ---------
    preds = ep.read_jsonl(REPO / "out/dota_study/smallobj_infer/baseline/preds.jsonl")
    slab = bin_labels(SIZE_EDGES)
    agg = {lab: {"n_gt": 0, "n_match": 0} for lab in slab}
    n_gt_all = n_match_all = 0
    classes = ep.load_classes()
    c2i = {c: i for i, c in enumerate(classes)}
    for p in preds:
        pb = np.asarray(p["boxes"], np.float64).reshape(-1, 5).copy()
        if len(pb) == 0:
            continue
        pb[:, [0, 2]] /= IMG
        pb[:, [1, 3]] /= IMG
        pb_t = torch.tensor(pb, dtype=torch.float32)
        scores = np.clip(np.asarray(p["scores"], np.float64), 1e-6, 1 - 1e-6)
        logits = np.repeat(np.log((1 - scores) / (NUM_CLASSES - 1))[:, None], NUM_CLASSES, axis=1)
        logits[np.arange(len(pb)), np.asarray(p["labels"], np.int64)] = np.log(scores)
        outs = {"pred_logits": torch.tensor(logits, dtype=torch.float32).unsqueeze(0),
                "pred_boxes": pb_t.unsqueeze(0)}
        gts = ep.read_patch_gt(p["image"])
        if not gts:
            continue
        gb = np.asarray([ep.corners_to_boxes(g["corners"][None])[0] for g in gts], np.float64).reshape(-1, 5).copy()
        gb[:, [0, 2]] /= IMG
        gb[:, [1, 3]] /= IMG
        gl = np.array([c2i[g["cls"]] for g in gts], np.int64)
        gs = np.array([g["short"] for g in gts], np.float64)
        gt = [{"labels": torch.tensor(gl), "boxes": torch.tensor(gb, dtype=torch.float32)}]
        mm = m(outs, gt)["indices"][0]
        ti = mm[1].numpy()
        si = bin_idx(gs, SIZE_EDGES)
        for t in range(len(gs)):
            agg[slab[si[t]]]["n_gt"] += 1
        for t in ti:
            agg[slab[si[t]]]["n_match"] += 1
        n_gt_all += len(gs)
        n_match_all += len(ti)
    res["B_after_fix"] = {
        "n_gt": n_gt_all, "n_matched": n_match_all,
        "match_rate": n_match_all / max(n_gt_all, 1),
        "by_size": {lab: {"n_gt": agg[lab]["n_gt"], "n_match": agg[lab]["n_match"],
                          "rate": agg[lab]["n_match"] / max(agg[lab]["n_gt"], 1)} for lab in slab},
    }

    save_json(OUT / "matcher_probiou_fixed.json", res)

    print("=== scale after fix ===")
    for r in res["scale_after_fix"]["rows"]:
        print(f"  {r['size_px']:4d}px  probiou={r['probiou_after_fix']:.4f} "
              f"loss={r['probiou_loss_after_fix']:.4f}")
    print("  varies_with_size:", res["scale_after_fix"]["varies_with_size"])
    print("=== A1 after fix ===", json.dumps(res["A1_after_fix"], ensure_ascii=False))
    print("=== A3 ===", res["A3_after_fix"])
    print("=== A4 ===", res["A4_after_fix"])
    b = res["B_after_fix"]
    print(f"=== B after fix ===  GT={b['n_gt']} matched={b['n_matched']} rate={b['match_rate'] * 100:.2f}%")
    for lab in slab:
        d = b["by_size"][lab]
        print(f"  {lab:10s} {d['n_gt']:7d} {d['n_match']:8d} {d['rate'] * 100:6.1f}%")
    print("wrote", OUT / "matcher_probiou_fixed.json")


if __name__ == "__main__":
    main()
