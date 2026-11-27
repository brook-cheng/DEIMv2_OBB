"""Q2: query utilisation bucketed by per-image GT count (optional light supplement).

Reuses the EXISTING baseline predictions (no new inference) and the reviewed
helpers from eval_patch.py (read_patch_gt / corners_to_boxes / _probiou_matrix).

For each patch image:
  * n_gt (DATASET GT, difficult==0 as loaded by read_patch_gt),
  * n_pred = predictions with score >= 0.05,
  * n_pred_on_gt = predictions whose best class-agnostic ProbIoU vs any GT >= 0.5,
  * gt_covered   = GT whose best ProbIoU vs any prediction >= 0.5,
  * small(<16px) coverage separately.
Buckets by n_gt: 0 / 1-5 / 6-15 / 16-30 / 31-100 / 100+.
Then quantifies "sparse waste" (unused queries on low-GT images) and
"dense shortage" (uncovered GT on high-GT images), plus the saturation curve in
query count (coverage vs number of predictions kept, by rank).

Caveat recorded in the output: ProbIoU >= 0.5 is used as the overlap criterion
(closed form, vectorised); it is NOT polygon IoU 0.5, so absolute counts are a
proxy consistent with the earlier "≈91/300 overlapping queries" statement, not an
exact reproduction of it.

Outputs: out/dota_study/q_supplement/q2_query_bucket.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path("/mnt/d/cx/thired/deimv2_daod")
sys.path.insert(0, str(REPO / "tools/analysis/dota_study/smallobj_infer"))
import eval_patch as ep  # noqa: E402

OUT = REPO / "out/dota_study/q_supplement"
PREDS = REPO / "out/dota_study/smallobj_infer/baseline/preds.jsonl"
CONF = 0.01
PROB_THR = 0.5
BUCKETS = [(0, 0), (1, 5), (6, 15), (16, 30), (31, 100), (101, 10 ** 9)]
BUCKET_LABELS = ["0", "1-5", "6-15", "16-30", "31-100", "100+"]
SAT_KS = [10, 25, 50, 100, 200, 300]


def save_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=float),
                    encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    preds = ep.read_jsonl(PREDS)
    print(f"baseline preds: {len(preds)} patches")

    rows = []
    for p in preds:
        gts = ep.read_patch_gt(p["image"])
        gt_xywhr = (np.asarray([ep.corners_to_boxes(g["corners"][None])[0] for g in gts],
                               np.float64).reshape(-1, 5)
                    if gts else np.zeros((0, 5), np.float64))
        gt_short = np.asarray([g["short"] for g in gts], np.float64) if gts else np.zeros(0)

        scores = np.asarray(p["scores"], np.float64)
        keep = scores >= CONF
        pred_xywhr = np.asarray(p["boxes"], np.float64)[keep].reshape(-1, 5)
        pred_scores = scores[keep]

        if len(gt_xywhr) == 0 or len(pred_xywhr) == 0:
            prob = np.zeros((len(gt_xywhr), len(pred_xywhr)))
        else:
            prob = ep._probiou_matrix(gt_xywhr, pred_xywhr)   # [M_gt, N_pred]

        n_gt = len(gt_xywhr)
        n_pred = len(pred_xywhr)
        if n_pred:
            pred_on_gt = int((prob.max(axis=0) >= PROB_THR).sum()) if n_gt else 0
        else:
            pred_on_gt = 0
        small = gt_short < 16.0
        if n_gt:
            gt_covered = int((prob.max(axis=1) >= PROB_THR).sum()) if n_pred else 0
            small_covered = (int((prob[small].max(axis=1) >= PROB_THR).sum())
                             if (small.any() and n_pred) else 0)
        else:
            gt_covered, small_covered = 0, 0

        # saturation: coverage of GT using only top-k highest-score predictions
        cov_k = {}
        if n_gt and n_pred:
            order = np.argsort(-pred_scores)
            for k in SAT_KS:
                kk = min(k, n_pred)
                cov_k[k] = float((prob[:, order[:kk]].max(axis=1) >= PROB_THR).mean())
        rows.append({
            "image": p["image"], "n_gt": n_gt, "n_small": int(small.sum()),
            "n_pred": n_pred, "pred_on_gt": pred_on_gt,
            "gt_covered": gt_covered, "small_covered": small_covered,
            "cov_k": cov_k,
        })

    def bucket_of(v: int) -> int:
        for i, (a, b) in enumerate(BUCKETS):
            if a <= v <= b:
                return i
        return len(BUCKETS) - 1

    def agg(sub: list[dict]) -> dict:
        n = len(sub)
        n_gt = sum(r["n_gt"] for r in sub)
        n_pred = sum(r["n_pred"] for r in sub)
        n_small = sum(r["n_small"] for r in sub)
        on_gt = sum(r["pred_on_gt"] for r in sub)
        covered = sum(r["gt_covered"] for r in sub)
        small_cov = sum(r["small_covered"] for r in sub)
        sat = {}
        for k in SAT_KS:
            vals = [r["cov_k"][k] for r in sub if k in r["cov_k"]]
            sat[str(k)] = float(np.mean(vals)) if vals else None
        return {
            "n_images": n,
            "mean_n_gt": n_gt / n if n else None,
            "mean_n_pred": n_pred / n if n else None,
            "mean_pred_on_gt": on_gt / n if n else None,
            "pred_on_gt_frac": on_gt / n_pred if n_pred else None,
            "unused_pred_frac": 1.0 - on_gt / n_pred if n_pred else None,
            "gt_coverage": covered / n_gt if n_gt else None,
            "small_gt_coverage": small_cov / n_small if n_small else None,
            "n_gt_total": n_gt,
            "n_small_total": n_small,
            "saturation_cov_by_topk": sat,
        }

    overall = agg(rows)
    by_bucket = {}
    for i, lab in enumerate(BUCKET_LABELS):
        sub = [r for r in rows if bucket_of(r["n_gt"]) == i]
        by_bucket[lab] = agg(sub) if sub else None

    # correlation: per-image GT count vs small-object coverage
    xs, ys = [], []
    for r in rows:
        if r["n_small"] >= 3:
            xs.append(r["n_gt"])
            ys.append(r["small_covered"] / r["n_small"])
    corr = float(np.corrcoef(xs, ys)[0, 1]) if len(xs) > 10 else None

    res = {
        "preds_file": str(PREDS),
        "conf_thresh": CONF,
        "overlap_criterion": "class-agnostic ProbIoU >= 0.5 (proxy, NOT polygon IoU 0.5)",
        "caveat": ("The earlier statement 'mean 91/300 queries overlap a GT' used polygon IoU 0.5; "
                   "here ProbIoU>=0.5 is a closed-form proxy, so compare qualitatively."),
        "overall": overall,
        "by_gt_count_bucket": by_bucket,
        "corr_n_gt_vs_small_coverage": corr,
        "n_images_with_ge3_small": len(xs),
        "buckets_px": [list(b) for b in BUCKETS],
        "bucket_labels": BUCKET_LABELS,
    }
    save_json(OUT / "q2_query_bucket.json", res)

    print("\n=== Q2 overall ===")
    print(f"  images={overall['n_images']} GT={overall['n_gt_total']} "
          f"mean_ngt={overall['mean_n_gt']:.2f} mean_npred={overall['mean_n_pred']:.1f}")
    print(f"  mean pred_on_gt={overall['mean_pred_on_gt']:.1f} "
          f"({overall['pred_on_gt_frac'] * 100:.1f}% of preds) "
          f"gt_coverage={overall['gt_coverage'] * 100:.2f}% "
          f"small(<16)_coverage={overall['small_gt_coverage'] * 100:.2f}%")
    print("\n=== Q2 by per-image GT count ===")
    for lab in BUCKET_LABELS:
        d = by_bucket[lab]
        if d is None:
            print(f"  {lab:8s} (empty)")
            continue
        gc = d["gt_coverage"]
        sc = d["small_gt_coverage"]
        print(f"  {lab:8s} imgs={d['n_images']:5d} mean_ngt={d['mean_n_gt']:7.2f} "
              f"on_gt={d['mean_pred_on_gt']:6.1f} ({d['pred_on_gt_frac'] * 100:5.1f}%) "
              f"gt_cov={(f'{gc * 100:5.1f}%' if gc is not None else '   n/a')} "
              f"small_cov={(f'{sc * 100:5.1f}%' if sc is not None else '   n/a')}")
    print("\n  saturation (GT coverage vs top-k preds, overall):")
    for k, v in overall["saturation_cov_by_topk"].items():
        if v is not None:
            print(f"    top-{k:>3s}: {v * 100:5.1f}%")
    print(f"\n  corr(n_gt, small coverage) = {corr:.4f} (n={len(xs)} images with >=3 small GT)")
    print("wrote", OUT / "q2_query_bucket.json")


if __name__ == "__main__":
    main()
