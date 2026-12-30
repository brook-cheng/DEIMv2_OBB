#!/usr/bin/env python3
"""Cluster-bootstrap CIs for official AP metrics (ProbIoU, COCO 101-point AP).

Precomputes per-prediction TP arrays for the official overall metric
(all labelTxt GTs including difficult) and the six size bins (non-difficult,
COCO-like ignore of predictions matched to out-of-bin GT), then resamples
original DOTA source images (orig_id = patch stem prefix before '__') with
B=2000 and fixed seed=20261230, exactly like aggregate_chain.py.

Usage:
  python ap_bootstrap.py --prepare --models sfz --ckpts last
  python ap_bootstrap.py --boot --models sfz --ckpts last
  python ap_bootstrap.py --prepare --models sfz d1_sch1 ... --ckpts last best2
  python ap_bootstrap.py --boot --models sfz ... --ckpts last best2
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path("/mnt/d/cx/thired/deimv2_daod")
HERE = Path(__file__).resolve().parent
EVAL_DIR = REPO / "out/dota_study/q_supplement/eval168_stage"
for p in (str(REPO), str(HERE), str(EVAL_DIR), str(REPO / "tools/analysis/dota_study/smallobj_infer")):
    if p not in sys.path:
        sys.path.insert(0, p)

import common as cm  # noqa: E402
import eval_patch as ep  # noqa: E402
from engine.eval.obb_eval import match_predictions  # noqa: E402
from engine.deim.obb_ops import batch_probiou  # noqa: E402
from engine.deim.obb_geometry import xyxyxyxy_to_xywhr  # noqa: E402

OUT = REPO / "out/dota_study/90ep_chain"
APD = OUT / "ap_boot"
IMG_DIR = Path("/mnt/d/cx/thired/out/yolo_teacher/dataset/small_cls6_16cls/val/images")
GT_DIR = Path("/mnt/d/cx/thired/small_cls6_handoff/labels/val_1024/labelTxt")
LABELS = ["<8", "[8,12)", "[12,16)", "[16,24)", "[24,32)", ">=32"]
EDGES = [(0, 8), (8, 12), (12, 16), (16, 24), (24, 32), (32, 1e30)]
IOUV = np.linspace(0.5, 0.95, 10)
NBOOT = 2000
SEED = 20261230
MODELS = ["sfz", "d1_sch1", "d1_sch2", "d2_tinyformer", "d3_qrefiner", "d5_dpgs"]
CKPTS = ["last", "best2"]

cm.REPO = REPO
cm.VAL_IMG_DIR = IMG_DIR
cm.VAL_PATCH_GT = GT_DIR
cm.CLASSES_FILE = REPO / "configs/custom_obb/dota15/classes.txt"
Classes = cm.load_classes()
CLS2ID = {c: i for i, c in enumerate(Classes)}
C = len(Classes)


def _read_raw_gt(stem: str):
    """All labelTxt rows (difficult included) exactly as dota_eval._parse_gt."""
    path = GT_DIR / f"{stem}.txt"
    corners, labels = [], []
    if path.exists():
        for line in path.read_text().splitlines():
            parts = line.strip().split()
            if len(parts) < 9:
                continue
            name = parts[8]
            if name not in CLS2ID:
                continue
            corners.append([float(x) for x in parts[:8]])
            labels.append(CLS2ID[name])
    if not corners:
        return np.zeros((0, 4, 2), np.float32), np.zeros(0, np.int64)
    return np.asarray(corners, np.float32).reshape(-1, 4, 2), np.asarray(labels, np.int64)


def _boxes_to_xywhr(boxes_px: np.ndarray) -> np.ndarray:
    if len(boxes_px) == 0:
        return np.zeros((0, 5), np.float32)
    t = xyxyxyxy_to_xywhr(torch.tensor(boxes_px, dtype=torch.float32).reshape(-1, 4, 2))
    return t.numpy().astype(np.float32).reshape(-1, 5)


def _round_like_detfile(boxes_px: np.ndarray):
    """Mimic write_overall_det_files + _parse_det_per_image rounding."""
    if len(boxes_px) == 0:
        return np.zeros((0, 5), np.float32)
    corners = cm.corners_from_boxes(np.asarray(boxes_px, np.float64))
    corners = np.round(corners, 2).astype(np.float32).reshape(-1, 4, 2)
    return _boxes_to_xywhr(corners)


def _load_shard_preds(model: str, ck: str, base: dict):
    shards = sorted((OUT / "shards" / model / ck).glob("shard_*.npz"))
    if not shards:
        raise FileNotFoundError(f"no shards for {model}/{ck}")
    keys = ["p_gpatch", "p_cls", "p_score", "p_cx", "p_cy", "p_w", "p_h", "p_theta"]
    d = {k: [] for k in keys}
    for p in shards:
        z = np.load(p)
        for k in keys:
            d[k].append(z[k])
    d = {k: np.concatenate(v, 0) for k, v in d.items()}
    P = len(base["patches"])
    if len(d["p_gpatch"]) != P * 300:
        raise RuntimeError(f"{model}/{ck}: unexpected pred rows {len(d['p_gpatch'])}")
    # p_gpatch is non-decreasing and every patch has exactly 300 rows
    starts = np.searchsorted(d["p_gpatch"], np.arange(P), side="left")
    ends = np.searchsorted(d["p_gpatch"], np.arange(P), side="right")
    if not np.all(ends - starts == 300):
        raise RuntimeError(f"{model}/{ck}: not 300 rows per patch")
    return d, starts, ends


def prepare(model: str, ck: str, base: dict, patch_names: list[str]) -> Path:
    t0 = time.time()
    d, starts, ends = _load_shard_preds(model, ck, base)
    P = len(patch_names)
    # cluster id per patch
    uniq = sorted(set(p.split("__")[0] for p in patch_names))
    cid = {x: i for i, x in enumerate(uniq)}
    patch_cluster = np.asarray([cid[p.split("__")[0]] for p in patch_names], np.int32)
    Ccl = len(uniq)
    gt_cnt = np.zeros((Ccl, C), np.int32)              # overall all GT
    gt_cnt_bin = np.zeros((Ccl, 6, C), np.int32)       # six bins non-difficult

    rec_patch, rec_cls, rec_score, rec_score_r, rec_elig, rec_tp10, rec_keep, rec_tpbin = (
        [], [], [], [], [], [], [], [])
    for i in range(P):
        stem = patch_names[i]
        s, e = int(starts[i]), int(ends[i])
        cl = patch_cluster[i]
        boxes = np.stack([d["p_cx"][s:e], d["p_cy"][s:e], d["p_w"][s:e],
                          d["p_h"][s:e], d["p_theta"][s:e]], -1).astype(np.float32)
        scores = d["p_score"][s:e].astype(np.float32)
        labels = d["p_cls"][s:e].astype(np.int64)
        raw_keep = scores >= 0.01
        # ---- overall: parse raw GT (difficult included)
        gtc, gtl = _read_raw_gt(stem)
        for c in gtl:
            gt_cnt[cl, int(c)] += 1
        if len(gtc):
            gt_xy = _boxes_to_xywhr(gtc)
        else:
            gt_xy = np.zeros((0, 5), np.float32)
        score_r = np.round(scores, 6)
        elig = raw_keep & (score_r > 0.01)
        tp10 = np.zeros((int(raw_keep.sum()), 10), bool) if raw_keep.any() else np.zeros((0, 10), bool)
        # map raw_keep rows
        if elig.any() and len(gtc):
            idx = np.nonzero(elig)[0]
            # IMPORTANT: dota_eval passes a torch tensor IoU to match_predictions
            # (torch dedup path). The numpy path used by eval_stratified has
            # different tie/dedup behavior. Reproduce dota_eval exactly here.
            corners_r = cm.corners_from_boxes(np.asarray(boxes[idx], np.float64))
            corners_r = np.round(corners_r, 2).astype(np.float32).reshape(-1, 4, 2)
            gt_t = torch.tensor(gtc, dtype=torch.float32).reshape(-1, 4, 2)
            det_t = torch.tensor(corners_r, dtype=torch.float32).reshape(-1, 4, 2)
            iou_t = batch_probiou(xyxyxyxy_to_xywhr(gt_t), xyxyxyxy_to_xywhr(det_t))
            correct = match_predictions(
                torch.tensor(labels[idx]), torch.tensor(gtl), iou_t, IOUV)
            # positions among raw_keep rows
            rk_pos = np.nonzero(raw_keep)[0]
            pos = np.searchsorted(rk_pos, idx)
            tp10[pos] = correct
        # ---- six bins: non-difficult GT
        gts = cm.read_patch_gt(stem)
        if gts:
            gtc6 = np.asarray([g["corners"] for g in gts], np.float32).reshape(-1, 4, 2)
            gtl6 = np.asarray([CLS2ID[g["cls"]] for g in gts], np.int64)
            gtshort = np.asarray([g["short"] for g in gts], np.float32)
            gtxy6 = np.asarray([cm.corners_to_boxes(g["corners"][None])[0] for g in gts],
                               np.float32).reshape(-1, 5)
        else:
            gtl6 = np.zeros(0, np.int64)
            gtshort = np.zeros(0, np.float32)
            gtxy6 = np.zeros((0, 5), np.float32)
        # accumulate bin GT counts via gtshort
        for c, sh in zip(gtl6, gtshort):
            for j, (lo, hi) in enumerate(EDGES):
                if lo <= sh < hi:
                    gt_cnt_bin[cl, j, int(c)] += 1
                    break
        nraw = int(raw_keep.sum())
        keep_bin = np.zeros((nraw, 6), bool)
        tp_bin = np.zeros((nraw, 6), bool)
        if nraw:
            idx_raw = np.nonzero(raw_keep)[0]
            pred_xy6 = boxes[idx_raw]
            iou6 = ep._probiou_matrix(gtxy6, pred_xy6) if len(gtxy6) else np.zeros((0, nraw), np.float64)
            pcls = labels[idx_raw]
            for j, (lo, hi) in enumerate(EDGES):
                in_m = (gtshort >= lo) & (gtshort < hi)
                if not in_m.any():
                    continue
                correct = match_predictions(pcls, gtl6[in_m], iou6[in_m], IOUV[:1])
                ignore = np.zeros(nraw, bool)
                out_m = ~in_m
                if out_m.any():
                    iou_out = iou6[out_m]
                    best_out = np.zeros(nraw, np.float64)
                    for gi, gcls in enumerate(gtl6[out_m]):
                        sel = pcls == gcls
                        if sel.any():
                            best_out[sel] = np.maximum(best_out[sel], iou_out[gi][sel])
                    ignore = best_out >= 0.5
                keep_bin[:, j] = ~ignore
                tp_bin[:, j] = correct[:, 0] & ~ignore
        rec_patch.append(np.full(nraw, i, np.int16))
        rec_cls.append(labels[raw_keep].astype(np.int16))
        rec_score.append(scores[raw_keep].astype(np.float32))
        rec_score_r.append(score_r[raw_keep].astype(np.float32))
        rec_elig.append(elig[raw_keep].astype(np.uint8))
        rec_tp10.append(tp10.astype(np.uint8))
        rec_keep.append(keep_bin.astype(np.uint8))
        rec_tpbin.append(tp_bin.astype(np.uint8))
    APD.mkdir(parents=True, exist_ok=True)
    fn = APD / f"det_{model}_{ck}.npz"
    np.savez_compressed(
        fn,
        patch=np.concatenate(rec_patch), cls=np.concatenate(rec_cls),
        score=np.concatenate(rec_score), score_r=np.concatenate(rec_score_r),
        elig=np.concatenate(rec_elig), tp10=np.concatenate(rec_tp10, 0),
        keep_bin=np.concatenate(rec_keep, 0), tp_bin=np.concatenate(rec_tpbin, 0),
        gt_cnt=gt_cnt, gt_cnt_bin=gt_cnt_bin, clusters=np.asarray(uniq),
    )
    print(f"[prepare] {model}/{ck}: det={sum(len(x) for x in rec_tp10)} "
          f"gt_all={int(gt_cnt.sum())} gt6={int(gt_cnt_bin.sum())} "
          f"clusters={Ccl} elapsed={time.time()-t0:.1f}s -> {fn}", flush=True)
    return fn


def _boot_ap_class(tp, scores, cluster_idx, gt_cluster, thrs, W, device):
    """Vectorized cluster-bootstrap AP for one class.

    tp: [D, T] bool, scores: [D], cluster_idx: [D] int, gt_cluster: [Ccl] counts,
    thrs: thresholds array. W: [B, Ccl] float32 weights.
    Returns [B, T] AP (101-point COCO-style trapezoid as engine compute_ap).
    """
    D, T = tp.shape
    B = W.shape[0]
    out = np.zeros((B, T), np.float32)
    if D == 0 or gt_cluster.sum() == 0:
        return out
    order = np.argsort(-scores, kind="stable")
    tp = tp[order]
    cl = cluster_idx[order]
    tp_t = torch.tensor(tp, dtype=torch.float32, device=device)         # [D,T]
    cl_t = torch.tensor(cl, dtype=torch.long, device=device)
    gt_t = torch.tensor(gt_cluster, dtype=torch.float32, device=device)  # [Ccl]
    xs = torch.linspace(0.0, 1.0, 1000, dtype=torch.float32, device=device)
    # chunk size by memory
    chunk = max(1, int(6e6 / max(D, 1)))
    chunk = min(chunk, 64)
    eps = 1e-12
    for b0 in range(0, B, chunk):
        b1 = min(B, b0 + chunk)
        Wc = torch.tensor(W[b0:b1], dtype=torch.float32, device=device)   # [b,C]
        wdet = Wc[:, cl_t]                                                # [b,D]
        den_cum = wdet.cumsum(1)
        gtw = Wc @ gt_t                                                   # [b]
        for t in range(T):
            if t == 0:
                prod = wdet * tp_t[:, t].unsqueeze(0)
            else:
                prod = wdet * tp_t[:, t].unsqueeze(0)
            tp_cum = prod.cumsum(1)
            recall = tp_cum / (gtw.unsqueeze(1) + eps)
            prec = tp_cum / (den_cum + eps)
            env = torch.cummax(prec.flip(1), dim=1).values.flip(1)        # [b,D]
            # binary search first index with recall >= x for 100 x values
            bsz = recall.shape[0]
            lo = torch.zeros((bsz, 1000), dtype=torch.long, device=device)
            hi = torch.full((bsz, 1000), D, dtype=torch.long, device=device)
            xrow = xs.unsqueeze(0).expand(bsz, -1)
            for _ in range(int(np.ceil(np.log2(max(D, 2)))) + 1):
                mid = (lo + hi) // 2
                inb = mid < D
                midc = mid.clamp(max=D - 1)
                val = recall.gather(1, midc)
                cond = inb & (val < xrow)
                lo = torch.where(cond, mid + 1, lo)
                hi = torch.where(cond, hi, mid)
            idx = lo  # first idx with recall>=x, D if none
            # gather values for interpolation
            i0 = (idx - 1).clamp(min=0)
            # previous point: idx==0 -> sentinel (recall 0, prec 1)
            r_prev = torch.where(idx == 0, torch.zeros_like(recall[:, :1]),
                                 recall.gather(1, i0.clamp(max=D - 1)))
            e_prev = torch.where(idx == 0, torch.ones_like(env[:, :1]),
                                 env.gather(1, i0.clamp(max=D - 1)))
            i1 = idx.clamp(max=D - 1)
            r_idx = recall.gather(1, i1)
            e_idx = env.gather(1, i1)
            frac = (xrow - r_prev) / (r_idx - r_prev + eps)
            p = e_prev + frac * (e_idx - e_prev)
            p = torch.where(idx >= D, torch.zeros_like(p), p)
            # x=0 sentinel precision 1; x=1 grid point included in xs (last)
            # trapezoid over the 1000-point grid, matching engine eval compute_ap
            ap = (0.5 * p[:, 0] + p[:, 1:-1].sum(1) + 0.5 * p[:, -1]) / 999.0
            out[b0:b1, t] = ap.cpu().numpy()
    return out


def boot(model: str, ck: str, base: dict, patch_names: list[str]) -> Path:
    t0 = time.time()
    fn = APD / f"det_{model}_{ck}.npz"
    z = np.load(fn, allow_pickle=False)
    uniq = [str(x) for x in z["clusters"]]
    cid = {x: i for i, x in enumerate(uniq)}
    Ccl = len(uniq)
    # cluster weight matrix identical to aggregate_chain.py RNG draw
    rng = np.random.default_rng(SEED)
    samp = rng.integers(0, Ccl, size=(NBOOT, Ccl))
    W = np.zeros((NBOOT, Ccl), np.float32)
    for b in range(NBOOT):
        W[b] = np.bincount(samp[b], minlength=Ccl).astype(np.float32)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    patch = z["patch"].astype(np.int64)
    patch_cluster = np.asarray([cid[p.split("__")[0]] for p in patch_names], np.int32)
    det_cluster = patch_cluster[patch]
    cls = z["cls"].astype(np.int64)
    elig = z["elig"].astype(bool)
    score_r = z["score_r"]
    score = z["score"]
    tp10 = z["tp10"].astype(bool)
    keep_bin = z["keep_bin"].astype(bool)
    tp_bin = z["tp_bin"].astype(bool)
    gt_cnt = z["gt_cnt"].astype(np.float64)          # [Ccl,C]
    gt_cnt_bin = z["gt_cnt_bin"].astype(np.float64)  # [Ccl,6,C]

    # overall
    classes = [c for c in range(C) if gt_cnt[:, c].sum() > 0]
    ap50 = np.zeros(NBOOT, np.float32)
    ap75 = np.zeros(NBOOT, np.float32)
    map5095 = np.zeros(NBOOT, np.float32)
    full_pt = {}
    cnt_ok = np.zeros(NBOOT, np.float32)
    # accumulate per class then average over valid classes
    ap_cls = {c: None for c in classes}
    for c in classes:
        m = elig & (cls == c)
        if not m.any():
            continue
        out = _boot_ap_class(tp10[m], score_r[m], det_cluster[m], gt_cnt[:, c], IOUV, W, device)
        ap_cls[c] = out
        # full-sample point: compute via W=ones (single row), using same function
        outf = _boot_ap_class(tp10[m], score_r[m], det_cluster[m], gt_cnt[:, c], IOUV,
                              np.ones((1, Ccl), np.float32), device)
        full_pt[c] = outf[0]
    # mask samples with zero GT weight per class
    for c, out in ap_cls.items():
        if out is None:
            continue
        gtw = W @ gt_cnt[:, c]
        ok = gtw > 0
        ap50 += np.where(ok, out[:, 0], 0.0)
        ap75 += np.where(ok, out[:, 5], 0.0)
        map5095 += np.where(ok, out.mean(1), 0.0)
        cnt_ok += ok
    denom = np.maximum(cnt_ok, 1)
    ap50 /= denom
    ap75 /= denom
    map5095 /= denom
    # full point means over classes global GT>0
    full_overall = {
        "AP50": float(np.mean([full_pt[c][0] for c in full_pt])),
        "AP75": float(np.mean([full_pt[c][5] for c in full_pt])),
        "mAP50_95": float(np.mean([full_pt[c].mean() for c in full_pt])),
    }
    # six bins AP50
    six = np.full((NBOOT, 6), np.nan, np.float32)
    six_pt = {}
    for j in range(6):
        classes_j = [c for c in range(C) if gt_cnt_bin[:, j, c].sum() > 0]
        if not classes_j:
            continue
        acc = np.zeros(NBOOT, np.float32)
        okc = np.zeros(NBOOT, np.float32)
        pts = []
        for c in classes_j:
            m = (score >= 0.01) & keep_bin[:, j] & (cls == c)
            if not m.any():
                continue
            out = _boot_ap_class(tp_bin[m][:, j:j + 1], score[m], det_cluster[m],
                                 gt_cnt_bin[:, j, c], IOUV[:1], W, device)
            gtw = W @ gt_cnt_bin[:, j, c]
            ok = gtw > 0
            acc += np.where(ok, out[:, 0], 0.0)
            okc += ok
            outf = _boot_ap_class(tp_bin[m][:, j:j + 1], score[m], det_cluster[m],
                                  gt_cnt_bin[:, j, c], IOUV[:1],
                                  np.ones((1, Ccl), np.float32), device)
            pts.append(float(outf[0, 0]))
        six[:, j] = acc / np.maximum(okc, 1)
        six_pt[LABELS[j]] = float(np.mean(pts)) if pts else None
    outp = APD / f"boot_{model}_{ck}.npz"
    np.savez_compressed(outp, ap50=ap50, ap75=ap75, map5095=map5095, six=six)
    meta = {"model": model, "ckpt": ck, "n_boot": NBOOT, "seed": SEED,
            "n_clusters": Ccl, "n_det_used": int(len(cls)),
            "precompute": {"full_point": full_overall, "six_AP50": six_pt},
            "elapsed_s": time.time() - t0}
    (APD / f"boot_meta_{model}_{ck}.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"[boot-ap] {model}/{ck}: point AP50={full_overall['AP50']:.4f} "
          f"AP75={full_overall['AP75']:.4f} mAP={full_overall['mAP50_95']:.4f} "
          f"six={[round(six_pt.get(l, float('nan')), 4) for l in LABELS]} "
          f"elapsed={time.time()-t0:.1f}s", flush=True)
    return outp


def aggregate(base: dict, patch_names: list[str]):
    out = {}
    for ck in CKPTS:
        base_file = APD / f"boot_sfz_{ck}.npz"
        if not base_file.exists():
            continue
        bz = np.load(base_file)
        base_meta = json.loads((APD / f"boot_meta_sfz_{ck}.json").read_text())
        for m in MODELS:
            if m == "sfz":
                continue
            fp = APD / f"boot_{m}_{ck}.npz"
            if not fp.exists():
                continue
            z = np.load(fp)
            meta = json.loads((APD / f"boot_meta_{m}_{ck}.json").read_text())
            entry = {}
            for key, b_arr, m_arr in [
                ("overall_AP50", bz["ap50"], z["ap50"]),
                ("overall_AP75", bz["ap75"], z["ap75"]),
                ("overall_mAP50_95", bz["map5095"], z["map5095"]),
            ]:
                diff = m_arr - b_arr
                lo, hi = np.percentile(diff, [2.5, 97.5])
                entry[key] = {
                    "point_model": meta["precompute"]["full_point"][key.replace("overall_", "")],
                    "point_base": base_meta["precompute"]["full_point"][key.replace("overall_", "")],
                    "point_diff": meta["precompute"]["full_point"][key.replace("overall_", "")] -
                                  base_meta["precompute"]["full_point"][key.replace("overall_", "")],
                    "ci95_diff": [float(lo), float(hi)],
                    "boot_diff_mean": float(diff.mean()),
                }
            for j, lab in enumerate(LABELS):
                diff = z["six"][:, j] - bz["six"][:, j]
                diff = diff[np.isfinite(diff)]
                lo, hi = np.percentile(diff, [2.5, 97.5])
                entry[f"size_AP50_{lab}"] = {
                    "point_model": meta["precompute"]["six_AP50"][lab],
                    "point_base": base_meta["precompute"]["six_AP50"][lab],
                    "point_diff": meta["precompute"]["six_AP50"][lab] -
                                  base_meta["precompute"]["six_AP50"][lab],
                    "ci95_diff": [float(lo), float(hi)],
                    "boot_diff_mean": float(diff.mean()),
                }
            out[f"{m}__{ck}__vs__sfz"] = entry
            print(f"[boot-ap-agg] {m}/{ck} AP50 diff {entry['overall_AP50']['point_diff']:+.4f} "
                  f"CI {entry['overall_AP50']['ci95_diff']}", flush=True)
    (OUT / "aggregates").mkdir(parents=True, exist_ok=True)
    (OUT / "aggregates" / "ap_bootstrap.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    (OUT / "aggregates" / "ap_bootstrap_meta.json").write_text(json.dumps({
        "resampling_unit": "original DOTA source image (orig_id = patch stem prefix before '__')",
        "n_boot": NBOOT, "rng_seed": SEED, "ci_method": "percentile 2.5/97.5 of paired diff",
        "metric_protocol": "official ProbIoU matching, COCO 101-point AP; overall uses dota_eval (all GT including difficult); size bins use eval_stratified protocol (non-difficult GT, out-of-bin matched predictions ignored)",
        "note": "Prediction boxes/scores are from the same shard outputs as all other chain metrics (shadow batch=8); reference JSON was evaluated with batch=4, P2 AP50 diff -0.0073pp.",
    }, indent=1), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--boot", action="store_true")
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--ckpts", nargs="+", default=CKPTS)
    args = ap.parse_args()
    base = np.load(OUT / "gt_base.npz")
    patch_names = [p.decode("utf-8") if isinstance(p, bytes) else str(p) for p in base["patches"]]
    if args.prepare:
        for m in args.models:
            for ck in args.ckpts:
                if not (OUT / "shards" / m / ck / "_DONE").exists():
                    print(f"[skip] {m}/{ck} not collected")
                    continue
                prepare(m, ck, base, patch_names)
    if args.boot:
        for m in args.models:
            for ck in args.ckpts:
                if not (APD / f"det_{m}_{ck}.npz").exists():
                    print(f"[skip] {m}/{ck} no det file")
                    continue
                boot(m, ck, base, patch_names)
    if args.aggregate:
        aggregate(base, patch_names)


if __name__ == "__main__":
    main()
