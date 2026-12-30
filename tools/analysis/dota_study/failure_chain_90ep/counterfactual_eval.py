#!/usr/bin/env python3
"""M4 same-weight counterfactual inference (no training, local only).

Modes:
  d5_off        --tiny_query_quota_enabled False (top-k selection only)
  d5_ratio R    --tiny_query_ratio=R, quota enabled
  d3_scale S    --multiply QueryContextRefiner content+box residuals by S
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO = Path("/mnt/d/cx/thired/deimv2_daod")
HERE = Path(__file__).resolve().parent
EVAL_DIR = REPO / "out/dota_study/q_supplement/eval168_stage"
for p in (str(REPO), str(HERE), str(EVAL_DIR), str(REPO / "tools/analysis/dota_study/smallobj_infer")):
    if p not in sys.path:
        sys.path.insert(0, p)

import common as cm  # noqa: E402
import eval_patch as ep  # noqa: E402
from geometry import corners_ccw, quad_iou_matrix  # noqa: E402
from shadow_forward import ShadowModel  # noqa: E402

TOOLS = HERE
OUT = REPO / "out/dota_study/90ep_chain/cf"
SIZE_BINS = [(0, 8), (8, 12), (12, 16), (16, 24), (24, 32), (32, 1e9)]
LABELS = ["<8", "[8,12)", "[12,16)", "[16,24)", "[24,32)", ">=32"]


def interpolate_d3_residual(c0, r0, c1, r1, s):
    """Interpolate d3 refiner outputs while keeping non-finite (inf) entries.

    Selected queries may carry anchor-invalid reference logits +/-inf that the
    base decoder tolerates because it only applies sigmoid downstream.  A naive
    c0 + s*(c1-c0) turns inf-inf into NaN (even at s=0 with 0*NaN).  For s=0/1
    return the exact endpoints; otherwise interpolate only finite entries and
    keep the original non-finite value from r1/c1.
    """
    if s == 0.0:
        return c0, r0
    if s == 1.0:
        return c1, r1
    fin_c = torch.isfinite(c0) & torch.isfinite(c1)
    out_c = torch.where(fin_c, c0 + s * (c1 - c0), c1)
    fin_r = torch.isfinite(r0) & torch.isfinite(r1)
    out_r = torch.where(fin_r, r0 + s * (r1 - r0), r1)
    return out_c, out_r
IMG_DIR = Path("/mnt/d/cx/thired/out/yolo_teacher/dataset/small_cls6_16cls/val/images")
GT_DIR = Path("/mnt/d/cx/thired/small_cls6_handoff/labels/val_1024/labelTxt")


def list_patches(limit=None):
    gt_dir = GT_DIR
    stems = sorted(p.stem for p in gt_dir.glob("*.txt"))
    if limit is not None:
        stems = stems[:limit]
    files = []
    for s in stems:
        cand = list(IMG_DIR.glob(s + ".*"))
        if not cand:
            raise FileNotFoundError(f"image missing for {s}")
        files.append(cand[0])
    return files


def apply_cf(sm: ShadowModel, mode: str, value: float | None):
    dec = sm.model.decoder
    info = {}
    if mode == "d5_off":
        before = bool(dec.tiny_query_quota_enabled)
        dec.tiny_query_quota_enabled = False
        info = {"before": before, "after": False, "tiny_query_ratio_kept": float(dec.tiny_query_ratio)}
    elif mode == "d5_ratio":
        before = float(dec.tiny_query_ratio)
        # Protocol M4: r=0 is the *true no-quota path* (enabled=False, which
        # uses the baseline `_select_topk`). The quota allocator's own
        # ratio<=0 branch still excludes anchor-invalid tokens, so it differs
        # from the no-quota path (P3 diagnostic: 73/300 tokens differ on
        # patch 1); we therefore do not use that branch for the r=0 arm.
        if float(value) <= 0.0:
            dec.tiny_query_quota_enabled = False
            dec.tiny_query_ratio = 0.0
        else:
            dec.tiny_query_quota_enabled = True
            dec.tiny_query_ratio = float(value)
        info = {"before": before, "after": float(value),
                "tiny_query_quota_enabled": bool(dec.tiny_query_quota_enabled),
                "r0_interpretation": "explicit no-quota path" if float(value) <= 0.0 else "quota allocator"}
    elif mode == "d3_scale":
        if dec.query_refiner is None:
            raise RuntimeError("d3_scale requested on model without query_refiner")
        scale = float(value)
        ref = dec.query_refiner
        orig = ref.forward
        def scaled_forward(self, query_content, ref_unact, memory, spatial_shapes, _orig=orig, _s=scale):
            c0 = query_content
            r0 = ref_unact.clone()
            c1, r1 = _orig(query_content, ref_unact, memory, spatial_shapes)
            return interpolate_d3_residual(c0, r0, c1, r1, _s)
        ref.forward = types.MethodType(scaled_forward, ref)
        info = {"scale": scale}
    elif mode == "bypass_resizer":
        rs = sm.model.resampler
        if rs is None or rs.__class__.__name__ != "ResizerNet":
            raise RuntimeError("bypass_resizer requested on model without ResizerNet")
        out_size = rs.out_size
        def naive_forward(x, _out_size=out_size):
            return F.interpolate(x, _out_size, mode="bilinear", align_corners=False)
        rs.forward = naive_forward
        info = {"mode": "bypass_resizer", "out_size": list(out_size),
                "interpretation": "learned residual resizer bypassed with naive bilinear resize"}
    elif mode == "sch2_grid_alpha":
        rs = sm.model.resampler
        if rs is None or rs.__class__.__name__ != "ResamplerNet":
            raise RuntimeError("sch2_grid_alpha requested on model without ResamplerNet")
        alpha = float(value)
        if not (0.0 <= alpha <= 1.0):
            raise ValueError("alpha must be in [0,1]")
        def blended_forward(x, targets=None, _a=alpha):
            d = rs.density_net(x)
            out_hw = rs.out_size if rs.out_size is not None else tuple(x.shape[-2:])
            grid = rs.build_sampling_grid(d, output_size=out_hw)
            H, W = grid.shape[-2:]
            dev, dt = grid.device, grid.dtype
            yy = (torch.arange(H, device=dev, dtype=dt) + 0.5) / H * 2.0 - 1.0
            xx = (torch.arange(W, device=dev, dtype=dt) + 0.5) / W * 2.0 - 1.0
            gid = torch.stack([
                xx.view(1, 1, W).expand(1, H, W),
                yy.view(1, H, 1).expand(1, H, W)], dim=1)
            grid_b = torch.clamp((1.0 - _a) * gid + _a * grid, -1.0, 1.0)
            grid_nhwc = grid_b.permute(0, 2, 3, 1).to(dtype=x.dtype)
            xw = F.grid_sample(x, grid_nhwc, mode="bilinear",
                               padding_mode="border", align_corners=False)
            return {"x": xw, "grid": grid_b, "density": d}
        rs.forward = blended_forward
        info = {"alpha": alpha,
                "interpretation": "grid alpha-blend with identity grid; same blended grid used for box mapping"}
    elif mode == "zero_f2":
        enc = sm.model.encoder
        if enc.__class__.__name__ != "PBMHybridEncoder":
            raise RuntimeError("zero_f2 requested on model without PBMHybridEncoder")
        orig = enc.forward
        def zero_f2_forward(feats, *a, **k):
            feats2 = list(feats)
            if len(feats2) > 0:
                feats2[0] = torch.zeros_like(feats2[0])
            return orig(feats2, *a, **k)
        enc.forward = zero_f2_forward
        info = {"zeroed": "feats[0] (F2/c1) entering PBM encoder",
                "interpretation": "same weights, F2 input branch zeroed (out-of-distribution intervention)"}
    else:
        raise ValueError(mode)
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--ckpt", default="last")
    ap.add_argument("--mode", required=True,
                    choices=["d5_off", "d5_ratio", "d3_scale", "bypass_resizer",
                             "sch2_grid_alpha", "zero_f2"])
    ap.add_argument("--value", type=float, default=None)
    ap.add_argument("--name", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--score-thr", type=float, default=0.01)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    if args.mode in ("d5_ratio", "d3_scale", "sch2_grid_alpha") and args.value is None:
        raise SystemExit(f"--value required for {args.mode}")
    cm.REPO = REPO
    cm.CLASSES_FILE = REPO / "configs/custom_obb/dota15/classes.txt"
    cm.VAL_IMG_DIR = IMG_DIR
    cm.VAL_PATCH_GT = GT_DIR
    ep.VAL_PATCH_GT = GT_DIR
    ep.SIZE_BINS = SIZE_BINS
    ep.SIZE_BIN_LABELS = LABELS
    classes = cm.load_classes()
    reg = json.loads((TOOLS / "registry_90ep.json").read_text(encoding="utf-8"))
    item = reg["models"][args.model]
    cfg = item["config"]
    w = item["weights"]
    ckpt = w[args.ckpt] if isinstance(w, dict) else w
    sm = ShadowModel(cfg, ckpt, device="cuda:0")
    cf_info = apply_cf(sm, args.mode, args.value)
    files = list_patches(args.limit)
    base = np.load(REPO / "out/dota_study/90ep_chain/gt_base.npz")
    offsets = base["gt_offsets"]
    e_cov_acc = {"n": 0, "covered": 0, "iou_sum": 0.0,
                 "by_bin": {lab: [0, 0, 0.0] for lab in LABELS}}
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    det_dir = out_dir / f"det_{args.name}"
    preds = []
    t0 = time.perf_counter()
    with torch.inference_mode():
        for b0 in range(0, len(files), args.batch_size):
            bfiles = files[b0:b0 + args.batch_size]
            with ThreadPoolExecutor(max_workers=args.workers) as ex:
                res = list(ex.map(lambda p: cm.preprocess_path(p, sm.size_hw), bfiles))
            x = torch.stack([r[0] for r in res])
            sizes = torch.tensor([r[1] for r in res], dtype=torch.float32)
            labels, boxes, scores, tr = sm.forward_batch(x, sizes)
            for i, f in enumerate(bfiles):
                if not (torch.isfinite(scores[i]).all() and torch.isfinite(boxes[i]).all()):
                    raise RuntimeError(
                        f"[cf {args.name}] non-finite prediction for {f.stem}; "
                        "refusing to write corrupted counterfactual results")
                preds.append({
                    "image": f.stem,
                    "labels": labels[i].numpy().astype(int).tolist(),
                    "boxes": boxes[i].numpy().astype(float).reshape(-1, 5).tolist(),
                    "scores": scores[i].numpy().astype(float).tolist(),
                })
                gp = b0 + i
                lo, hi = int(offsets[gp]), int(offsets[gp + 1])
                if hi > lo:
                    e = tr["e_boxes"][i].float().clone()
                    e[:, :4] *= 1024.0
                    e_q = corners_ccw(e)
                    gt_q = torch.tensor(base["g_quads_px"][lo:hi], dtype=torch.float32,
                                        device=sm.device)
                    iou = quad_iou_matrix(gt_q, e_q).max(dim=1).values.cpu().numpy()
                    bb = np.asarray(base["g_bin6"][lo:hi], dtype=np.int64)
                    for bi in range(6):
                        mm = bb == bi
                        if mm.any():
                            e_cov_acc["by_bin"][LABELS[bi]][0] += int(mm.sum())
                            e_cov_acc["by_bin"][LABELS[bi]][1] += int((iou[mm] >= 0.5).sum())
                            e_cov_acc["by_bin"][LABELS[bi]][2] += float(iou[mm].sum())
                    e_cov_acc["n"] += int(iou.size)
                    e_cov_acc["covered"] += int((iou >= 0.5).sum())
                    e_cov_acc["iou_sum"] += float(iou.sum())
            if (b0 // args.batch_size + 1) % 50 == 0:
                print(f"[cf {args.name}] {b0+len(bfiles)}/{len(files)} elapsed={time.perf_counter()-t0:.1f}s", flush=True)
    infer_s = time.perf_counter() - t0
    preds.sort(key=lambda p: p["image"])
    strat = ep.eval_stratified(preds, classes, args.score_thr)
    overall = ep.eval_overall(preds, classes, args.score_thr, det_dir)
    e_cov = {
        "n_gt": e_cov_acc["n"],
        "covered": e_cov_acc["covered"],
        "coverage": e_cov_acc["covered"] / max(1, e_cov_acc["n"]),
        "mean_iou": e_cov_acc["iou_sum"] / max(1, e_cov_acc["n"]),
        "by_bin": {
            lab: {"n": v[0], "covered": v[1],
                  "coverage": v[1] / max(1, v[0]),
                  "mean_iou": v[2] / max(1, v[0])}
            for lab, v in e_cov_acc["by_bin"].items()},
    }
    res = {
        "name": args.name, "model": args.model, "ckpt": args.ckpt, "checkpoint": ckpt,
        "mode": args.mode, "cf_info": cf_info, "n_patches": len(preds),
        "infer_s": infer_s, "overall": overall, "by_size": strat,
        "size_bins_px": SIZE_BINS, "labels": LABELS, "e_coverage": e_cov,
    }
    outp = out_dir / f"cf_{args.name}.json"
    outp.write_text(json.dumps(res, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    print(f"[cf {args.name}] AP50={overall['AP50']:.4f} mAP50-95={overall['mAP50_95']:.4f} "
          f"| E_cov={e_cov['coverage']:.4f} mean_iou={e_cov['mean_iou']:.4f} | "
          + " ".join(f"{l}:{strat[l].get('mAP50', float('nan')):.4f}" for l in LABELS), flush=True)
    print("wrote", outp, flush=True)


if __name__ == "__main__":
    main()
